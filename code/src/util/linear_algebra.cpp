#include <torch/extension.h>
#include <vector>
#include <algorithm>

/**
 * @brief Generate ICform matrix directly: 
 * ICform = blkDiag(scale1 * I_{k0+1}, scale1 * I_{n-k0-1} - scale2 * C_K^\top (C_K C_K^T)^{-1} C_K) )
 * 
 * This function combines the generation of M and the construction of ICform into a single step
 * to avoid intermediate memory allocation and copy operations.
 * 
 * ICform is an n x n matrix.
 * The top-left (k0+1) x (k0+1) block is scale1 * I.
 * The bottom-right block involves M generated from K_list.
 * 
 * @param K_list The K list of indices defining the block structure.
 * @param n The total dimension of the matrix ICform.
 * @param k0 The index offset. M starts affecting ICform from index k0+1.
 * @param scale1 The scaling factor for the identity matrix part.
 * @param scale2 The scaling factor for the M matrix part.
 */
torch::Tensor generate_ICform(
    const std::vector<int64_t>& K_list, 
    int64_t n, 
    int64_t k0, 
    double scale1, 
    double scale2) {
    
    auto options = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor ICform = torch::zeros({n, n}, options);
    double* ICform_data = ICform.data_ptr<double>();

    // 1. top-left block and bottom-right block base: blkDiag(scale1 * I_{k0 + 1}, scale1 * I_{n - k0 - 1})
    for (int64_t i = 0; i < n; ++i) {
        ICform_data[i * n + i] = scale1;
    }

    if (K_list.empty()) return ICform;

    int64_t current_block_size = 1;
    int64_t block_first_index = K_list[0];
    int64_t total_K = K_list.size();

    auto process_block = [&](int64_t start_idx, int64_t size) {
        int64_t row_start = k0 + 1 + (start_idx > 0 ? (start_idx - 1) : 0);
        int64_t row_end = k0 + 1 + start_idx + size;

        if (row_start >= n) return;
        int64_t actual_row_end = std::min(row_end, n);
        int64_t actual_block_dim = actual_row_end - row_start;

        if (start_idx == 0) {
            // special case: block includes the first row of M
            // then this block corresponds to identity matrix in ICform
            for (int64_t i = row_start; i < actual_row_end; ++i) {
                ICform_data[i * n + i] -= scale2;
            }
            // Note: In this case, the block does not need to subtract the mean term because it is already all zeros
        } else {
            // Standard logic: subtract the centering term (scale2 / block_dim) * Ones
            double val_to_subtract = 1 / static_cast<double>(actual_block_dim);
            for (int64_t r = row_start; r < actual_row_end; ++r) {
                for (int64_t c = row_start; c < actual_row_end; ++c) {
                    if (r != c) {
                        ICform_data[r * n + c] += scale2 * val_to_subtract;
                    }
                    else {
                        ICform_data[r * n + c] -= scale2 * (1 - val_to_subtract);
                    }
                }
            }
        }
    };

    // Traverse K_list to identify consecutive blocks
    for (int64_t i = 1; i < total_K; ++i) {
        if (K_list[i] == K_list[i - 1] + 1) {
            current_block_size++;
        } else {
            process_block(block_first_index, current_block_size);
            current_block_size = 1;
            block_first_index = K_list[i];
        }
    }
    // Final block
    process_block(block_first_index, current_block_size);

    return ICform;
}

/**
 * @brief Compute H = (1/rho)*I + PDJ^T * ICform * PDJ efficiently which ICform in here is as defined below.
 * 
 * ICform structure:
 * - top-left: scale1 * I_{k0+1}, in manuscript scale1 = 1 / (rho + beta/rho)
 * - bottom-right: scale1 * I_{n-k0-1} - scale2 * C_K^top (C_K C_K^T)^{-1} C_K, in manuscript scale2 = - 1 / (rho + beta/rho)
 * 
 */
torch::Tensor generate_hingeSMW_H(
    torch::Tensor PDJ, 
    const std::vector<int64_t>& K_list, 
    int64_t k0, 
    double scale1, 
    double scale2,
    double rho) {
    
    int64_t n = PDJ.size(0);
    int64_t m = PDJ.size(1);
    auto options = PDJ.options();

    // 1. calculate H = (1/rho)*I + scale1 * (PDJ^T * PDJ)
    // This utilizes the initial diagonal part of ICform (scale1 * I)
    torch::Tensor H = (1.0 / rho) * torch::eye(m, options);
    H += scale1 * torch::mm(PDJ.t(), PDJ);

    if (K_list.empty()) return H;

    // Define a lambda function to process blocks for updating H
    auto process_block_H = [&](int64_t start_idx, int64_t size) {
        int64_t row_start = k0 + 1 + (start_idx > 0 ? (start_idx - 1) : 0);
        int64_t row_end = k0 + 1 + start_idx + size;

        if (row_start >= n) return;
        int64_t actual_row_end = std::min(row_end, n);
        int64_t actual_block_dim = actual_row_end - row_start;
        if (actual_block_dim <= 0) return;

        // Extract the corresponding PDJ submatrix for the block (Rows: row_start to row_end, Cols: all)
        torch::Tensor PDJ_sub = PDJ.slice(0, row_start, actual_row_end);

        if (start_idx == 0) {
            // Special case: only subtract the diagonal correction -scale2 * PDJ_sub^T * PDJ_sub
            H -= scale2 * torch::mm(PDJ_sub.t(), PDJ_sub);
        } else {
            // Standard case: subtract -scale2 * (PDJ_sub^T * PDJ_sub - (1/S) * sum_v * sum_v^T)
            // Expanded as: -scale2 * (PDJ_sub^T * PDJ_sub) + (scale2 / S) * (sum_v * sum_v^T)
            
            // Calculate PDJ_sub^T * PDJ_sub
            H -= scale2 * torch::mm(PDJ_sub.t(), PDJ_sub);

            // Calculate column sum vector v (size: m)
            torch::Tensor sum_v = PDJ_sub.sum(0).unsqueeze(1); // [m, 1]
            
            // Add the centering term: (scale2 / S) * v * v^T
            double val_to_add = scale2 / static_cast<double>(actual_block_dim);
            H += val_to_add * torch::mm(sum_v, sum_v.t());
        }
    };

    // Traverse K_list to identify consecutive blocks (logic consistent with generate_ICform)
    int64_t current_block_size = 1;
    int64_t block_first_index = K_list[0];

    for (size_t i = 1; i < K_list.size(); ++i) {
        if (K_list[i] == K_list[i - 1] + 1) {
            current_block_size++;
        } else {
            process_block_H(block_first_index, current_block_size);
            current_block_size = 1;
            block_first_index = K_list[i];
        }
    }
    // Process the last block
    process_block_H(block_first_index, current_block_size);

    return H;
}

/**
 * @brief Compute y = ICform * x efficiently.
 * 
 * ICform structure:
 * - top-left: scale1 * I_{k0+1}, in manuscript scale1 = 1 / (rho + beta/rho)
 * - bottom-right: scale1 * I_{n-k0-1} - scale2 * C_K^top (C_K C_K^T)^{-1} C_K, in manuscript scale2 = - 1 / (rho + beta/rho)
 * 
 */
torch::Tensor matvec_ICform(
    torch::Tensor x, 
    const std::vector<int64_t>& K_list, 
    int64_t k0, 
    double scale1, 
    double scale2) {
    
    int64_t n = x.size(0);
    // 1. Initialize y = scale1 * x
    torch::Tensor y = scale1 * x.clone();

    if (K_list.empty()) return y;

    // Define a lambda function to process blocks for updating y
    auto process_block_vec = [&](int64_t start_idx, int64_t size) {
        int64_t row_start = k0 + 1 + (start_idx > 0 ? (start_idx - 1) : 0);
        int64_t row_end = k0 + 1 + start_idx + size;

        if (row_start >= n) return;
        int64_t actual_row_end = std::min(row_end, n);
        
        // Get views of the current block in x and y
        auto x_sub = x.narrow(0, row_start, actual_row_end - row_start);
        auto y_sub = y.narrow(0, row_start, actual_row_end - row_start);

        if (start_idx == 0) {
            // Special case: y_sub = y_sub - scale2 * x_sub
            y_sub.sub_(scale2 * x_sub);
        } else {
            // Standard case: y_sub = y_sub - scale2 * (I - 1/S * Ones) * x_sub
            // Equivalent to: y_sub -= scale2 * (x_sub - mean(x_sub))
            auto mean_val = x_sub.mean();
            y_sub.sub_(scale2 * (x_sub - mean_val));
        }
    };

    // Traverse K_list to identify consecutive blocks (logic consistent with generate_ICform)
    int64_t current_block_size = 1;
    int64_t block_first_index = K_list[0];

    for (size_t i = 1; i < K_list.size(); ++i) {
        if (K_list[i] == K_list[i - 1] + 1) {
            current_block_size++;
        } else {
            process_block_vec(block_first_index, current_block_size);
            current_block_size = 1;
            block_first_index = K_list[i];
        }
    }
    // Final block
    process_block_vec(block_first_index, current_block_size);

    return y;
}


// Helper function to find breaks in K
void get_blocks(
    const std::vector<int64_t>& K, 
    std::vector<int64_t>& k_starts, 
    std::vector<int64_t>& k_ends
) {
    if (K.empty()) return;
    k_starts.push_back(0);
    for (size_t i = 0; i < K.size() - 1; ++i) {
        if (K[i+1] - K[i] != 1) {
            k_ends.push_back(i);
            k_starts.push_back(i + 1);
        }
    }
    k_ends.push_back(K.size() - 1);
}

/**
 * @brief Generate the sparse matrix VIinv used in the SC1 loss optimization.
 * 
 * VIinv is constructed based on the provided Mid_vec, K, invD_vec, A_vec, mu, and rho.
 * The resulting matrix is sparse and follows a specific block structure defined by K.
 * 
 * @param Mid_vec A tensor representing the mid values used in the construction.
 * @param K A vector of indices defining the block structure.
 * @param invD_vec A tensor representing the inverse diagonal values.
 * @param A_vec A tensor representing the A values used in the construction.
 * @param mu A double value used in the construction.
 * @param rho A double value used in the construction.
 * @return A sparse tensor representing the VIinv matrix.
 */
torch::Tensor generate_VIinv(
    torch::Tensor Mid_vec, 
    std::vector<int64_t> K, 
    torch::Tensor invD_vec, 
    torch::Tensor A_vec, 
    double mu, 
    double rho
) {
    auto mid_t = Mid_vec.cpu().contiguous().to(torch::kFloat64);
    auto invd_t = invD_vec.cpu().contiguous().to(torch::kFloat64);
    auto a_t = A_vec.cpu().contiguous().to(torch::kFloat64);

    double* mid_ptr = mid_t.data_ptr<double>();
    double* invd_ptr = invd_t.data_ptr<double>();
    double* a_ptr = a_t.data_ptr<double>();

    int64_t k_len = K.size();
    int64_t vec_len = invd_t.numel();

    std::vector<int64_t> row_list;
    std::vector<int64_t> col_list;
    std::vector<double> val_list;
    
    row_list.reserve(k_len * 4);
    col_list.reserve(k_len * 4);
    val_list.reserve(k_len * 4);

    if (k_len == 0) {
        for (int64_t idx = 0; idx < vec_len; ++idx) {
            row_list.push_back(idx);
            col_list.push_back(idx);
            val_list.push_back(invd_ptr[idx] * (1.0 + a_ptr[idx]) / rho);
        }
        auto options_idx = torch::TensorOptions().dtype(torch::kLong);
        auto options_val = torch::TensorOptions().dtype(torch::kFloat64);
        torch::Tensor indices = torch::stack({
            torch::tensor(row_list, options_idx),
            torch::tensor(col_list, options_idx)
        });
        torch::Tensor values = torch::tensor(val_list, options_val);

        return torch::sparse_coo_tensor(indices, values, {vec_len, vec_len});
    }

    if (K[0] > 0) {
        // Handle leading gap
        for (int64_t idx = 0; idx < K[0]; ++idx) {
            row_list.push_back(idx);
            col_list.push_back(idx);
            val_list.push_back(invd_ptr[idx] * (1.0 + a_ptr[idx]) / rho);
        }
    }

    std::vector<int64_t> k_starts, k_ends;
    get_blocks(K, k_starts, k_ends);

    int64_t num_blocks = k_starts.size();
    
    // Temporary buffers for block calculation to avoid reallocation
    std::vector<double> r, e, u, v, delta, w1, w2;
    size_t max_n = 100; 
    r.reserve(max_n); e.reserve(max_n); u.reserve(max_n);
    v.reserve(max_n); delta.reserve(max_n); w1.reserve(max_n); w2.reserve(max_n);

    for (int64_t i = 0; i < num_blocks; ++i) {
        int64_t idx_start = k_starts[i];
        int64_t idx_end = k_ends[i];
        int64_t sub_k_len = idx_end - idx_start + 1;
        int64_t n = sub_k_len + 1;
        int64_t global_start = K[idx_start];

        if (global_start + n > vec_len) continue;

        // Resize buffers
        r.resize(n); e.resize(n); u.resize(n);
        v.resize(n); delta.resize(n); w1.resize(n); w2.resize(n);

        // Pointers to current block data
        double* sub_a_ptr = mid_ptr + global_start;
        double* d_ptr = invd_ptr + global_start;
        double* c_ptr = a_ptr + global_start;

        // 1. Calculate r, R_val
        double R_val = 0.0;
        for(int64_t j=0; j<n; ++j) {
            r[j] = 1.0 / sub_a_ptr[j];
            R_val += r[j];
        }
        double sigma = 1.0 / R_val;

        // 2. Calculate e, u, v, delta, S_v
        double S_v = 0.0;
        for(int64_t j=0; j<n; ++j) {
            e[j] = 1.0 + mu * c_ptr[j];
            u[j] = d_ptr[j] * r[j];
            v[j] = d_ptr[j] * e[j] * r[j];
            delta[j] = d_ptr[j] + d_ptr[j] * d_ptr[j] * r[j] * e[j];
            S_v += v[j];
        }

        // 3. Calculate w1, w2
        double kappa = 1.0 / static_cast<double>(n);
        double term = sigma * kappa * S_v;
        
        for(int64_t j=0; j<n; ++j) {
            w1[j] = kappa * delta[j] - term * u[j];
            w2[j] = -sigma * u[j];
        }

        // 4. Fill X_local
        // X_local = diag(delta) + w1 * c^T + w2 * v^T
        // X_local /= rho
        for (int64_t r_idx = 0; r_idx < n; ++r_idx) {
            double w1_r = w1[r_idx];
            double w2_r = w2[r_idx];
            double delta_r = delta[r_idx];
            int64_t global_r = global_start + r_idx;

            for (int64_t c_idx = 0; c_idx < n; ++c_idx) {
                double val = w1_r * c_ptr[c_idx] + w2_r * v[c_idx];
                if (r_idx == c_idx) {
                    val += delta_r;
                }
                val /= rho;

                row_list.push_back(global_r);
                col_list.push_back(global_start + c_idx);
                val_list.push_back(val);
            }
        }

        if (i < num_blocks - 1) {
            int64_t k_val_current_end = K[k_ends[i]];
            int64_t k_val_next_start = K[k_starts[i+1]];
            int64_t gap_start = k_val_current_end + 2;
            int64_t gap_end = k_val_next_start - 1;
            
            if (gap_start <= gap_end) {
                for (int64_t idx = gap_start; idx <= gap_end; ++idx) {
                    if (idx < vec_len) {
                        row_list.push_back(idx);
                        col_list.push_back(idx);
                        val_list.push_back(invd_ptr[idx] * (1.0 + a_ptr[idx]) / rho);
                    }
                }
            }
        }
    }

    int64_t last_k_val = K.back();

    for (int64_t idx = last_k_val + 2; idx < vec_len; ++idx) {
        row_list.push_back(idx);
        col_list.push_back(idx);
        val_list.push_back(invd_ptr[idx] * (1.0 + a_ptr[idx]) / rho);
    }

    auto options_idx = torch::TensorOptions().dtype(torch::kLong);
    auto options_val = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor indices = torch::stack({
        torch::tensor(row_list, options_idx),
        torch::tensor(col_list, options_idx)
    });
    torch::Tensor values = torch::tensor(val_list, options_val);

    return torch::sparse_coo_tensor(indices, values, {vec_len, vec_len});
}

/**
* @brief Generate the sparse matrix J used in the SC1 loss optimization.
 * 
 * J is constructed based on the provided Iset and A_diag.
 * The resulting matrix is sparse and follows a specific block structure defined by the connectivity in Iset.
 * 
 * @param num_row The number of rows (and columns) in the resulting square matrix J.
 * @param Iset A tensor representing the indices of edges in the graph.
 * @param A_diag A tensor representing the diagonal values A used in the construction.
 * @return A sparse tensor representing the J matrix.
 */

torch::Tensor generate_SC1_J(int64_t num_row, std::vector<int64_t> Iset, torch::Tensor A_diag) {
    // 1. Prepare data
    auto options = A_diag.options(); 
    
    // Ensure A_diag is on CPU and contiguous
    auto A_diag_cpu = A_diag.to(torch::kCPU).contiguous();
    
    // Create boolean array for edges
    // B's i-th row connects node i and i+1
    std::vector<bool> has_edge(num_row - 1, false);
    for (int64_t edge_idx : Iset) {
        if (edge_idx >= 0 && edge_idx < num_row - 1) {
            has_edge[edge_idx] = true;
        }
    }

    std::vector<int64_t> rows;
    std::vector<int64_t> cols;
    std::vector<double> values; 
    
    // Reserve memory
    rows.reserve(num_row * 4);
    cols.reserve(num_row * 4);
    values.reserve(num_row * 4);

    AT_DISPATCH_FLOATING_TYPES(A_diag_cpu.scalar_type(), "generate_SC1_J", ([&] {
        scalar_t* a_ptr = A_diag_cpu.data_ptr<scalar_t>();
        bool is_scalar_A = (A_diag.numel() == 1);

        for (int64_t i = 0; i < num_row; ) {
            int64_t start = i;
            int64_t end = i;
            
            double sum_A = 0.0;
            sum_A += static_cast<double>(is_scalar_A ? a_ptr[0] : a_ptr[start]);

            while (end < num_row - 1 && has_edge[end]) {
                end++;
                sum_A += static_cast<double>(is_scalar_A ? a_ptr[0] : a_ptr[end]);
            }

            int64_t count = end - start + 1;
            double block_val = 1.0 / (static_cast<double>(count) + sum_A);

            for (int64_t r = start; r <= end; ++r) {
                for (int64_t c = start; c <= end; ++c) {
                    rows.push_back(r);
                    cols.push_back(c);
                    values.push_back(block_val);
                }
            }

            i = end + 1;
        }
    }));

    int64_t nnz = values.size();
    
    auto indices = torch::empty({2, nnz}, torch::kLong);
    int64_t* indices_ptr = indices.data_ptr<int64_t>();
    
    for (int64_t k = 0; k < nnz; ++k) {
        indices_ptr[k] = rows[k];
        indices_ptr[nnz + k] = cols[k];
    }
    
    auto values_tensor = torch::from_blob(values.data(), {nnz}, torch::kDouble).clone();
    
    if (A_diag.scalar_type() != torch::kDouble) {
        values_tensor = values_tensor.to(A_diag.scalar_type());
    }
    
    indices = indices.to(options.device());
    values_tensor = values_tensor.to(options.device());

    return torch::sparse_coo_tensor(indices, values_tensor, {num_row, num_row}, options.layout(torch::kSparse));
}

/**
 * @brief Apply VIinv to a matrix X efficiently: Y = VIinv * X.
 * 
 * VIinv is a block diagonal matrix with rank-2 updates in blocks.
 * Y = (1/rho) * [ (diag(delta) + w1*c^T + w2*v^T) * X ]
 *   = (1/rho) * [ delta * X + w1 * (c^T * X) + w2 * (v^T * X) ]
 * 
 * @param X Input matrix (N x M).
 * @param Mid_vec, K, invD_vec, A_vec, mu, rho Parameters defining VIinv.
 * @return Y Output matrix (N x M).
 */
torch::Tensor apply_VIinv(
    torch::Tensor X, 
    torch::Tensor Mid_vec, 
    std::vector<int64_t> K, 
    torch::Tensor invD_vec, 
    torch::Tensor A_vec, 
    double mu, 
    double rho
) {
    auto mid_t = Mid_vec.cpu().contiguous().to(torch::kFloat64);
    auto invd_t = invD_vec.cpu().contiguous().to(torch::kFloat64);
    auto a_t = A_vec.cpu().contiguous().to(torch::kFloat64);
    
    // Ensure X is double and on CPU
    auto X_cont = X.cpu().contiguous().to(torch::kFloat64);
    
    int64_t N = X_cont.size(0);
    int64_t M = (X_cont.dim() > 1) ? X_cont.size(1) : 1;
    
    // If X is 1D, treat as (N, 1)
    bool is_1d = (X_cont.dim() == 1);
    if (is_1d) {
        X_cont = X_cont.view({N, 1});
    }
    
    auto Y = torch::zeros_like(X_cont);
    
    double* mid_ptr = mid_t.data_ptr<double>();
    double* invd_ptr = invd_t.data_ptr<double>();
    double* a_ptr = a_t.data_ptr<double>();
    double* x_ptr = X_cont.data_ptr<double>();
    double* y_ptr = Y.data_ptr<double>();
    
    int64_t vec_len = invd_t.numel(); // Should match N
    
    // Helper to process non-block indices (diagonal scaling)
    auto process_diag = [&](int64_t start, int64_t end) {
        for (int64_t i = start; i <= end; ++i) {
            if (i >= vec_len) break;
            double scale = invd_ptr[i] * (1.0 + a_ptr[i]) / rho;
            for (int64_t j = 0; j < M; ++j) {
                y_ptr[i * M + j] = scale * x_ptr[i * M + j];
            }
        }
    };

    if (K.empty()) {
        process_diag(0, vec_len - 1);
        if (is_1d) return Y.squeeze(1);
        return Y;
    }

    // Handle leading gap
    if (K[0] > 0) {
        process_diag(0, K[0] - 1);
    }

    std::vector<int64_t> k_starts, k_ends;
    get_blocks(K, k_starts, k_ends);
    int64_t num_blocks = k_starts.size();
    
    // Buffers
    std::vector<double> r, e, u, v, delta, w1, w2;
    size_t max_n = 100; 
    r.reserve(max_n); e.reserve(max_n); u.reserve(max_n);
    v.reserve(max_n); delta.reserve(max_n); w1.reserve(max_n); w2.reserve(max_n);
    
    // Buffers for dot products (size M)
    std::vector<double> cTx(M), vTx(M);

    for (int64_t i = 0; i < num_blocks; ++i) {
        int64_t idx_start = k_starts[i];
        int64_t idx_end = k_ends[i];
        int64_t sub_k_len = idx_end - idx_start + 1;
        int64_t n = sub_k_len + 1;
        int64_t global_start = K[idx_start];

        if (global_start + n > vec_len) continue;

        // Resize buffers
        if (static_cast<size_t>(n) > r.capacity()) {
             r.resize(n); e.resize(n); u.resize(n);
             v.resize(n); delta.resize(n); w1.resize(n); w2.resize(n);
        } else {
             // Just ensure size is correct, capacity is enough
             r.resize(n); e.resize(n); u.resize(n);
             v.resize(n); delta.resize(n); w1.resize(n); w2.resize(n);
        }

        double* sub_a_ptr = mid_ptr + global_start;
        double* d_ptr = invd_ptr + global_start;
        double* c_ptr = a_ptr + global_start;

        // 1. Calculate parameters (same as generate_VIinv)
        double R_val = 0.0;
        for(int64_t j=0; j<n; ++j) {
            r[j] = 1.0 / sub_a_ptr[j];
            R_val += r[j];
        }
        double sigma = 1.0 / R_val;

        double S_v = 0.0;
        for(int64_t j=0; j<n; ++j) {
            e[j] = 1.0 + mu * c_ptr[j];
            u[j] = d_ptr[j] * r[j];
            v[j] = d_ptr[j] * e[j] * r[j];
            delta[j] = d_ptr[j] + d_ptr[j] * d_ptr[j] * r[j] * e[j];
            S_v += v[j];
        }

        double kappa = 1.0 / static_cast<double>(n);
        double term = sigma * kappa * S_v;
        
        for(int64_t j=0; j<n; ++j) {
            w1[j] = kappa * delta[j] - term * u[j];
            w2[j] = -sigma * u[j];
        }
        
        // 2. Compute c^T * X_block and v^T * X_block
        std::fill(cTx.begin(), cTx.end(), 0.0);
        std::fill(vTx.begin(), vTx.end(), 0.0);
        
        for (int64_t r_idx = 0; r_idx < n; ++r_idx) {
            int64_t global_r = global_start + r_idx;
            double c_val = c_ptr[r_idx];
            double v_val = v[r_idx];
            
            for (int64_t m = 0; m < M; ++m) {
                double x_val = x_ptr[global_r * M + m];
                cTx[m] += c_val * x_val;
                vTx[m] += v_val * x_val;
            }
        }
        
        // 3. Compute Y_block
        // Y = (delta * X + w1 * cTx + w2 * vTx) / rho
        for (int64_t r_idx = 0; r_idx < n; ++r_idx) {
            int64_t global_r = global_start + r_idx;
            double delta_val = delta[r_idx];
            double w1_val = w1[r_idx];
            double w2_val = w2[r_idx];
            
            for (int64_t m = 0; m < M; ++m) {
                double x_val = x_ptr[global_r * M + m];
                double val = delta_val * x_val + w1_val * cTx[m] + w2_val * vTx[m];
                y_ptr[global_r * M + m] = val / rho;
            }
        }

        // Handle gaps
        if (i < num_blocks - 1) {
            int64_t k_val_current_end = K[k_ends[i]];
            int64_t k_val_next_start = K[k_starts[i+1]];
            int64_t gap_start = k_val_current_end + 2;
            int64_t gap_end = k_val_next_start - 1;
            
            if (gap_start <= gap_end) {
                process_diag(gap_start, gap_end);
            }
        }
    }
    
    int64_t last_k_val = K.back();
    process_diag(last_k_val + 2, vec_len - 1);
    
    if (is_1d) return Y.squeeze(1);
    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("generate_ICform", &generate_ICform, "Generate ICform matrix directly in hinge loss (C++ optimized)");
    m.def("generate_hingeSMW_H", &generate_hingeSMW_H, "Compute H matrix in hinge loss (C++ optimized)");
    m.def("matvec_ICform", &matvec_ICform, "Compute y = ICform * x in hinge loss (C++ optimized)");
    m.def("generate_VIinv", &generate_VIinv, "Generate VIinv sparse matrix for BCE loss (C++ optimized)");
    m.def("apply_VIinv", &apply_VIinv, "Apply VIinv to a matrix X efficiently (C++ optimized)");
    m.def("generate_SC1_J", &generate_SC1_J, "Generate J matrix for SC1 loss (C++ optimized)");
}