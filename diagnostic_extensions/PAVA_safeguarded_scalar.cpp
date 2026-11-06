#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <pybind11/stl.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>

namespace py = pybind11;

// ============================================================================
// Constants
// ============================================================================
const double GRAD_TOL = 1e-10;   // Tolerance for gradient checks (superquantile)
const double EQ_TOL = 1e-12;     // Tolerance for equality checks (block merging)
const double NEWTON_TOL = 1e-14; // Tolerance for Newton solver convergence

// ============================================================================
// Helper Functions
// ============================================================================

inline double safe_1divexp(double x) {
    if (x > 0) {
        return 1.0 / (1.0 + std::exp(-x));
    } else {
        double ex = std::exp(x);
        return ex / (1.0 + ex);
    }
}

inline double safe_expdivexp2(double x) {
    if (x > 0) {
        double ex_neg = std::exp(-x);
        double denom = 1.0 + ex_neg;
        return ex_neg / (denom * denom);
    } else {
        double ex = std::exp(x);
        double denom = 1.0 + ex;
        return ex / (denom * denom);
    }
}

inline double log1exp(double x) {
    if (x > 0) {
        return x + std::log1p(std::exp(-x));
    } else {
        return std::log1p(std::exp(x));
    }
}

// Objective function gradient for Binary Cross Entropy
// f(z) = sigma * log(1+exp(z)) + rho/2 * (z-m)^2
// g(z) = sigma * sigmoid(z) + rho * (z-m)
inline double log_fun_grad(double sigma, double rho, double m, double z) {
    return sigma * safe_1divexp(z) + rho * (z - m);
}

// Hessian for Binary Cross Entropy
// h(z) = sigma * sigmoid'(z) + rho
inline double log_fun_hessian(double sigma, double rho, double z) {
    return sigma * safe_expdivexp2(z) + rho;
}

// Objective function for Binary Cross Entropy
inline double logistic_fun(double sigma, double rho, double m, double z) {
    return sigma * log1exp(z) + 0.5 * rho * (z - m) * (z - m);
}

// ============================================================================
// Individual Solvers
// ============================================================================

enum class SolverCallStage {
    Initial,
    MergeCheck,
    FinalBlock
};

struct PAVAStats {
    int64_t initial_solver_calls = 0;
    int64_t merge_check_solver_calls = 0;
    int64_t finalization_solver_calls = 0;
    int64_t backward_merges = 0;
    int64_t forward_merges = 0;
    int64_t output_block_count = 0;
    int64_t merged_block_count = 0;
    int64_t max_block_size = 0;
};

inline void record_solver_call(PAVAStats* stats, SolverCallStage stage) {
    if (stats == nullptr) return;
    if (stage == SolverCallStage::Initial) {
        stats->initial_solver_calls += 1;
    } else if (stage == SolverCallStage::FinalBlock) {
        stats->finalization_solver_calls += 1;
    }
}

double solve_hinge_scalar(double sigma, double rho, double m) {
    if (m <= -1.0) return m;
    double val = m - sigma / rho;
    if (val > -1.0) return val;
    return -1.0;
}

double solve_smoothed_hinge_scalar(double sigma, double rho, double m) {
    if (m <= -1.0) return m;
    double val1 = (m * rho - sigma) / (rho + sigma);
    double val2 = m - sigma / rho;
    if (m <= sigma / rho) {
        return val1;
    } else {
        return val2;
    }
}

double solve_binary_scalar(double sigma, double rho, double m, double x0 = 0.0) {
    TORCH_CHECK(std::isfinite(sigma) && sigma >= 0.0 &&
                std::isfinite(rho) && rho > 0.0 && std::isfinite(m),
                "Invalid convex BCE scalar parameters");
    if (sigma == 0.0) return m;

    // The increasing scalar gradient has its unique root in [m-sigma/rho,m].
    // Expand by one representable value for saturated-sigmoid cancellation.
    double lower = std::nextafter(m - sigma / rho, -INFINITY);
    double upper = std::nextafter(m, INFINITY);
    TORCH_CHECK(std::isfinite(lower) && std::isfinite(upper),
                "BCE scalar bracket is not representable");
    double x = std::isfinite(x0) ? std::max(lower, std::min(upper, x0))
                                : lower + 0.5 * (upper - lower);
    const double scale = std::max(1.0, std::max(sigma, rho * std::abs(m)));

    // Every other step bisects: even in an extreme saturated case the bracket
    // contracts, unlike returning the last point after capped backtracking.
    for (int iteration = 0; iteration < 256; ++iteration) {
        const double sigmoid = safe_1divexp(x);
        const double gradient = sigma * sigmoid + rho * (x - m);
        if (std::abs(gradient) <= NEWTON_TOL * scale) return x;
        if (gradient > 0.0) upper = x;
        else lower = x;
        const double width = upper - lower;
        if (width <= NEWTON_TOL * std::max(1.0, std::abs(x)))
            return lower + 0.5 * width;

        const double hessian = sigma * sigmoid * (1.0 - sigmoid) + rho;
        double candidate = x - gradient / hessian;
        if ((iteration % 2) == 1 || !std::isfinite(candidate) ||
                candidate <= lower || candidate >= upper)
            candidate = lower + 0.5 * width;
        x = candidate;
    }
    TORCH_CHECK(false, "Safeguarded BCE scalar root did not converge");
}

inline double solve_scalar(
    const std::string& loss,
    double sigma,
    double rho,
    double m,
    double x0,
    PAVAStats* stats,
    SolverCallStage stage
) {
    record_solver_call(stats, stage);
    if (loss == "hinge") {
        return solve_hinge_scalar(sigma, rho, m);
    } else if (loss == "smoothed_hinge") {
        return solve_smoothed_hinge_scalar(sigma, rho, m);
    }
    return solve_binary_scalar(sigma, rho, m, x0);
}

// ============================================================================
// Data Structures
// ============================================================================

struct Block {
    int start; // inclusive
    int end;   // exclusive
    double sigma_sum;
    double m_sum;
    double val;
    
    int size() const { return end - start; }
};

inline void finalize_stats(
    int64_t n,
    const std::vector<Block>& blocks,
    PAVAStats* stats
) {
    if (stats == nullptr) return;
    stats->output_block_count = static_cast<int64_t>(blocks.size());
    stats->max_block_size = 0;
    stats->merged_block_count = 0;
    for (const auto& b : blocks) {
        stats->max_block_size = std::max<int64_t>(stats->max_block_size, b.size());
        if (b.size() > 1) {
            stats->merged_block_count += 1;
        }
    }
    if (stats->max_block_size == 0 && n > 0) {
        stats->max_block_size = 1;
    }
}

inline py::dict stats_to_dict(int64_t n, const PAVAStats& stats) {
    py::dict out;
    out["n"] = n;
    out["initial_solver_calls"] = stats.initial_solver_calls;
    out["merge_check_solver_calls"] = stats.merge_check_solver_calls;
    out["finalization_solver_calls"] = stats.finalization_solver_calls;
    out["total_solver_calls"] =
        stats.initial_solver_calls + stats.finalization_solver_calls;
    out["backward_merges"] = stats.backward_merges;
    out["forward_merges"] = stats.forward_merges;
    out["total_merges"] = stats.backward_merges + stats.forward_merges;
    out["output_block_count"] = stats.output_block_count;
    out["merged_block_count"] = stats.merged_block_count;
    out["max_block_size"] = stats.max_block_size;
    out["pooled_adjacencies"] = n - stats.output_block_count;
    return out;
}

// ============================================================================
// PAVA Implementations
// ============================================================================

// ----------------------------------------------------------------------------
// General PAVA (Stack-based)
// ----------------------------------------------------------------------------
std::vector<Block> run_general_pava(
    const torch::Tensor& sigma_array,
    const torch::Tensor& m_array,
    double rho,
    const std::string& loss,
    PAVAStats* stats = nullptr
) {
    int64_t n = sigma_array.size(0);
    auto sigma_ptr = sigma_array.data_ptr<double>();
    auto m_ptr = m_array.data_ptr<double>();
    
    // Pre-calculate initial values in parallel
    std::vector<double> initial_vals(n);
    
    at::parallel_for(0, n, 2048, [&](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            if (loss == "hinge") {
                initial_vals[i] = solve_hinge_scalar(sigma_ptr[i], rho, m_ptr[i]);
            } else if (loss == "smoothed_hinge") {
                initial_vals[i] = solve_smoothed_hinge_scalar(sigma_ptr[i], rho, m_ptr[i]);
            } else {
                initial_vals[i] = solve_binary_scalar(sigma_ptr[i], rho, m_ptr[i], m_ptr[i]);
            }
        }
    });
    if (stats != nullptr) {
        stats->initial_solver_calls += n;
    }

    std::vector<Block> stack;
    stack.reserve(n);
    
    int64_t i = 0;
    while (i < n) {
        Block b;
        b.start = i;
        b.end = i + 1;
        b.sigma_sum = sigma_ptr[i];
        b.m_sum = m_ptr[i];
        b.val = initial_vals[i];
        
        // Optimization: Look ahead for decreasing sequence in initial_vals
        // If initial_vals[j] < initial_vals[j-1], they must be merged.
        int64_t j = i + 1;
        while (j < n && initial_vals[j] < initial_vals[j-1]) {
            b.end = j + 1;
            b.sigma_sum += sigma_ptr[j];
            b.m_sum += m_ptr[j];
            j++;
        }
        
        // Bidirectional merge: check both backward (stack) and forward (future elements)
        bool flag1 = false;
        bool flag2 = false;
        
        do {
            flag1 = false;
            flag2 = false;
            
            double avg_sigma = b.sigma_sum / b.size();
            double avg_m = b.m_sum / b.size();
            
            // 1. Backward Check (Merge with stack)
            if (!stack.empty()) {
                double prev_val = stack.back().val;
                if (loss == "hinge") {
                    double curr_val = solve_scalar(loss, avg_sigma, rho, avg_m, avg_m, stats, SolverCallStage::MergeCheck);
                    if (prev_val > curr_val) flag1 = true;
                } else if (loss == "smoothed_hinge") {
                    double curr_val = solve_scalar(loss, avg_sigma, rho, avg_m, avg_m, stats, SolverCallStage::MergeCheck);
                    if (prev_val > curr_val) flag1 = true;
                } else {
                    // Binary: check gradient at prev_val
                    // If g(prev_val) > 0, then optimal z < prev_val.
                    if (log_fun_grad(avg_sigma, rho, avg_m, prev_val) > GRAD_TOL) {
                        flag1 = true;
                    }
                }
                
                if (flag1) {
                    Block prev = stack.back();
                    stack.pop_back();
                    b.start = prev.start;
                    b.sigma_sum += prev.sigma_sum;
                    b.m_sum += prev.m_sum;
                    if (stats != nullptr) {
                        stats->backward_merges += 1;
                    }
                    
                    // Update averages for forward check
                    avg_sigma = b.sigma_sum / b.size();
                    avg_m = b.m_sum / b.size();
                }
            }
            
            // 2. Forward Check (Merge with next elements)
            if (j < n) {
                if (loss == "hinge") {
                    double curr_val = solve_scalar(loss, avg_sigma, rho, avg_m, avg_m, stats, SolverCallStage::MergeCheck);
                    if (curr_val > initial_vals[j]) flag2 = true;
                } else if (loss == "smoothed_hinge") {
                    double curr_val = solve_scalar(loss, avg_sigma, rho, avg_m, avg_m, stats, SolverCallStage::MergeCheck);
                    if (curr_val > initial_vals[j]) flag2 = true;
                } else {
                    // Binary: check gradient at initial_vals[j]
                    // If g(initial_vals[j]) < 0, then optimal z > initial_vals[j].
                    if (log_fun_grad(avg_sigma, rho, avg_m, initial_vals[j]) < -GRAD_TOL) {
                        flag2 = true;
                    }
                }
                
                if (flag2) {
                    b.end = j + 1;
                    b.sigma_sum += sigma_ptr[j];
                    b.m_sum += m_ptr[j];
                    j++;
                    if (stats != nullptr) {
                        stats->forward_merges += 1;
                    }
                    
                    // Fast forward decreasing sequence
                    while (j < n && initial_vals[j] < initial_vals[j-1]) {
                        b.end = j + 1;
                        b.sigma_sum += sigma_ptr[j];
                        b.m_sum += m_ptr[j];
                        j++;
                        if (stats != nullptr) {
                            stats->forward_merges += 1;
                        }
                    }
                }
            }
            
        } while (flag1 || flag2);
        
        // Re-solve only if the block was actually pooled.
        // For singleton blocks, b.val already equals the exact individual solution.
        {
             if (b.size() > 1) {
                 double avg_sigma = b.sigma_sum / b.size();
                 double avg_m = b.m_sum / b.size();
                 b.val = solve_scalar(loss, avg_sigma, rho, avg_m, b.val, stats, SolverCallStage::FinalBlock);
             }
        }
        stack.push_back(b);
        i = j;
    }

    finalize_stats(n, stack, stats);
    
    return stack;
}

// ----------------------------------------------------------------------------
// Reference Refined PAVA (chain-merging pass algorithm)
// ----------------------------------------------------------------------------
std::vector<Block> run_refined_original_pava(
    const torch::Tensor& sigma_array,
    const torch::Tensor& m_array,
    double rho,
    const std::string& loss,
    PAVAStats* stats = nullptr
) {
    int64_t n = sigma_array.size(0);
    auto sigma_ptr = sigma_array.data_ptr<double>();
    auto m_ptr = m_array.data_ptr<double>();

    std::vector<Block> blocks;
    blocks.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        double val = solve_scalar(loss, sigma_ptr[i], rho, m_ptr[i], m_ptr[i], stats, SolverCallStage::Initial);
        blocks.push_back({static_cast<int>(i), static_cast<int>(i + 1), sigma_ptr[i], m_ptr[i], val});
    }

    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<Block> next_blocks;
        next_blocks.reserve(blocks.size());

        int64_t i = 0;
        while (i < static_cast<int64_t>(blocks.size())) {
            int64_t j = i;
            while (j < static_cast<int64_t>(blocks.size()) - 1 && blocks[j].val > blocks[j + 1].val + EQ_TOL) {
                j++;
            }

            if (j > i) {
                double sigma_sum = 0.0;
                double m_sum = 0.0;
                int block_size_sum = 0;
                for (int64_t k = i; k <= j; ++k) {
                    sigma_sum += blocks[k].sigma_sum;
                    m_sum += blocks[k].m_sum;
                    block_size_sum += blocks[k].size();
                }
                double avg_sigma = sigma_sum / block_size_sum;
                double avg_m = m_sum / block_size_sum;
                double merged_val = solve_scalar(
                    loss,
                    avg_sigma,
                    rho,
                    avg_m,
                    blocks[i].val,
                    stats,
                    SolverCallStage::FinalBlock
                );
                next_blocks.push_back({blocks[i].start, blocks[j].end, sigma_sum, m_sum, merged_val});
                if (stats != nullptr) {
                    stats->forward_merges += (j - i);
                }
                changed = true;
                i = j + 1;
            } else {
                next_blocks.push_back(blocks[i]);
                i += 1;
            }
        }
        blocks.swap(next_blocks);
    }

    finalize_stats(n, blocks, stats);
    return blocks;
}

// ----------------------------------------------------------------------------
// Superquantile Optimized PAVA (Expansion-based)
// ----------------------------------------------------------------------------
std::vector<Block> run_superquantile_pava(
    const torch::Tensor& sigma_array,
    const torch::Tensor& m_array,
    double rho,
    const std::string& loss,
    int64_t firstnozeroindex,
    PAVAStats* stats = nullptr
) {
    int64_t n = sigma_array.size(0);
    auto sigma_ptr = sigma_array.data_ptr<double>();
    auto m_ptr = m_array.data_ptr<double>();
    
    // Initial check (trivial case)
    // In Python: if firstnozeroindex == 0 or len(x)==1 or x[idx-1] <= x[idx] ...
    // But here we don't have x yet. The Python code uses x_old (from individual_solver).
    // We need to compute initial individual solutions first?
    // The Python code initializes PAVA_solver with individual solutions.
    // So we should probably compute individual solutions first to check the condition.
    
    // However, for efficiency, we can compute them on demand or just compute all.
    // Let's compute all individual solutions first as "x_old".
    std::vector<double> x_old(n);
    
    at::parallel_for(0, n, 2048, [&](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            if (loss == "hinge") {
                x_old[i] = solve_hinge_scalar(sigma_ptr[i], rho, m_ptr[i]);
            } else if (loss == "smoothed_hinge") {
                x_old[i] = solve_smoothed_hinge_scalar(sigma_ptr[i], rho, m_ptr[i]);
            } else {
                x_old[i] = solve_binary_scalar(sigma_ptr[i], rho, m_ptr[i], m_ptr[i]);
            }
        }
    });
    if (stats != nullptr) {
        stats->initial_solver_calls += n;
    }
    
    if (n == 1) {
        std::vector<Block> blocks;
        blocks.reserve(n);
        for(int i=0; i<n; ++i) {
            blocks.push_back({i, i+1, sigma_ptr[i], m_ptr[i], x_old[i]});
        }
        finalize_stats(n, blocks, stats);
        return blocks;
    }

    // For superquantile weights there are at most two "special" boundaries:
    // 1. zero weights -> first positive weight
    // 2. first positive weight -> constant positive tail
    // We only need to seed the expansion around the first local violation
    // among those boundaries.
    int64_t violation_left = -1;
    int64_t check_start = std::max((int64_t)0, firstnozeroindex - 1);
    int64_t check_end = std::min(n - 2, firstnozeroindex);
    for (int64_t k = check_start; k <= check_end; ++k) {
        if (x_old[k] > x_old[k + 1] + EQ_TOL) {
            violation_left = k;
            break;
        }
    }

    if (violation_left < 0) {
        // No violation near the superquantile transition(s).
        // Return blocks as individual items.
        std::vector<Block> blocks;
        blocks.reserve(n);
        for(int i=0; i<n; ++i) {
            blocks.push_back({i, i+1, sigma_ptr[i], m_ptr[i], x_old[i]});
        }
        finalize_stats(n, blocks, stats);
        return blocks;
    }

    // Seed the expansion with the first violated pair.
    int64_t i = violation_left;
    
    // Current merged block
    Block cur_block;
    cur_block.start = i;
    cur_block.end = i + 2;
    cur_block.sigma_sum = sigma_ptr[i] + sigma_ptr[i+1];
    cur_block.m_sum = m_ptr[i] + m_ptr[i+1];
    
    int64_t i_backward = i - 1;
    int64_t i_forward = i + 2;
    
    // Helper to solve current block
    auto solve_cur = [&](SolverCallStage stage) {
        double avg_sigma = cur_block.sigma_sum / cur_block.size();
        double avg_m = cur_block.m_sum / cur_block.size();
        return solve_scalar(loss, avg_sigma, rho, avg_m, avg_m, stats, stage);
    };
    
    bool flag1 = false;
    bool flag2 = false;
    
    auto update_flags = [&]() {
        double avg_sigma = cur_block.sigma_sum / cur_block.size();
        double avg_m = cur_block.m_sum / cur_block.size();
        
        if (loss == "hinge" || loss == "smoothed_hinge") {
            // For hinge and smoothed_hinge, we check values directly
            cur_block.val = solve_cur(SolverCallStage::MergeCheck);
            flag1 = (i_backward >= 0 && cur_block.val < x_old[i_backward]);
            flag2 = (i_forward < n && cur_block.val > x_old[i_forward]);
        } else {
            // For binary, check gradients
            // Python: log_fun_grad(..., x_old[i_backward]) > 0
            // Use GRAD_TOL to avoid numerical noise.
            flag1 = (i_backward >= 0 && log_fun_grad(avg_sigma, rho, avg_m, x_old[i_backward]) > GRAD_TOL);
            flag2 = (i_forward < n && log_fun_grad(avg_sigma, rho, avg_m, x_old[i_forward]) < -GRAD_TOL);
        }
    };
    
    update_flags();
    
    while (flag1 || flag2) {
        if (flag1 && flag2) {
            // Merge both
            cur_block.start = i_backward;
            cur_block.sigma_sum += sigma_ptr[i_backward];
            cur_block.m_sum += m_ptr[i_backward];
            i_backward--;
            if (stats != nullptr) {
                stats->backward_merges += 1;
            }
            
            cur_block.end = i_forward + 1;
            cur_block.sigma_sum += sigma_ptr[i_forward];
            cur_block.m_sum += m_ptr[i_forward];
            i_forward++;
            if (stats != nullptr) {
                stats->forward_merges += 1;
            }
        } else if (flag1) {
            // Merge backward
            cur_block.start = i_backward;
            cur_block.sigma_sum += sigma_ptr[i_backward];
            cur_block.m_sum += m_ptr[i_backward];
            i_backward--;
            if (stats != nullptr) {
                stats->backward_merges += 1;
            }
        } else {
            // Merge forward
            cur_block.end = i_forward + 1;
            cur_block.sigma_sum += sigma_ptr[i_forward];
            cur_block.m_sum += m_ptr[i_forward];
            i_forward++;
            if (stats != nullptr) {
                stats->forward_merges += 1;
            }
        }
        update_flags();
    }

    cur_block.val = solve_cur(SolverCallStage::FinalBlock);

    // Construct result blocks
    std::vector<Block> blocks;
    // 1. Pre-merged blocks
    for (int k = 0; k <= i_backward; ++k) {
        blocks.push_back({k, k+1, sigma_ptr[k], m_ptr[k], x_old[k]});
    }
    // 2. Merged block
    blocks.push_back(cur_block);
    // 3. Post-merged blocks
    for (int k = i_forward; k < n; ++k) {
        blocks.push_back({k, k+1, sigma_ptr[k], m_ptr[k], x_old[k]});
    }

    finalize_stats(n, blocks, stats);
    
    return blocks;
}

// ============================================================================
// Main Interface
// ============================================================================

std::tuple<torch::Tensor, std::vector<int64_t>> run_PAVA(
    torch::Tensor sigma_array,
    torch::Tensor m_array,
    double rho,
    std::string loss,
    std::string sigma_type,
    int64_t firstnozeroindex,
    bool need_Iset
) {
    // Ensure inputs are double and on CPU (for now)
    // If they are on GPU, we might need to move them or write CUDA kernels.
    // Assuming CPU for this implementation as per previous context.
    
    bool is_hinge = (loss == "hinge");
    bool is_superquantile = (sigma_type == "superquantile");
    
    std::vector<Block> blocks;
    
    if (is_superquantile) {
        blocks = run_superquantile_pava(sigma_array, m_array, rho, loss, firstnozeroindex, nullptr);
    } else {
        blocks = run_general_pava(sigma_array, m_array, rho, loss, nullptr);
    }
    
    // Construct Result
    int64_t n = sigma_array.size(0);
    auto options = sigma_array.options();
    torch::Tensor res = torch::zeros(n, options);
    auto res_ptr = res.data_ptr<double>();
    
    std::vector<int64_t> Iset;
    
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];
        
        // Fill result
        for (int k = b.start; k < b.end; ++k) {
            res_ptr[k] = b.val;
        }
        
        if (need_Iset) {
            // Add indices [start, end-1)
            // Note: Python code adds +1 for hinge
            int offset = is_hinge ? 1 : 0;
            for (int k = b.start; k < b.end - 1; ++k) {
                Iset.push_back(k + offset);
            }

            // Check boundary with next block
            if (i < blocks.size() - 1) {
                const auto& next_b = blocks[i+1];
                // Check equality
                // Python uses torch.isclose(x[i], x[i+1])
                // Here we check b.val and next_b.val
                bool equal = std::abs(b.val - next_b.val) < EQ_TOL;
                
                if (is_hinge) {
                    // Python: if equal
                    if (equal) {
                        Iset.push_back(b.end - 1 + offset);
                    }
                } else {
                    // Python: if equal
                    if (equal) {
                        Iset.push_back(b.end - 1 + offset);
                    }
                }
            }
        }
    }
    
    return std::make_tuple(res, Iset);
}

std::tuple<torch::Tensor, std::vector<int64_t>, py::dict> run_PAVA_with_stats(
    torch::Tensor sigma_array,
    torch::Tensor m_array,
    double rho,
    std::string loss,
    std::string sigma_type,
    int64_t firstnozeroindex,
    bool need_Iset
) {
    bool is_hinge = (loss == "hinge");
    bool is_superquantile = (sigma_type == "superquantile");

    PAVAStats stats;
    std::vector<Block> blocks;

    if (is_superquantile) {
        blocks = run_superquantile_pava(sigma_array, m_array, rho, loss, firstnozeroindex, &stats);
    } else {
        blocks = run_general_pava(sigma_array, m_array, rho, loss, &stats);
    }

    int64_t n = sigma_array.size(0);
    auto options = sigma_array.options();
    torch::Tensor res = torch::zeros(n, options);
    auto res_ptr = res.data_ptr<double>();

    std::vector<int64_t> Iset;

    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];

        for (int k = b.start; k < b.end; ++k) {
            res_ptr[k] = b.val;
        }

        if (need_Iset) {
            int offset = is_hinge ? 1 : 0;
            for (int k = b.start; k < b.end - 1; ++k) {
                Iset.push_back(k + offset);
            }

            if (i < blocks.size() - 1) {
                const auto& next_b = blocks[i+1];
                bool equal = std::abs(b.val - next_b.val) < EQ_TOL;
                if (equal) {
                    Iset.push_back(b.end - 1 + offset);
                }
            }
        }
    }

    return std::make_tuple(res, Iset, stats_to_dict(n, stats));
}

std::tuple<torch::Tensor, std::vector<int64_t>, py::dict> run_PAVA_refined_original_with_stats(
    torch::Tensor sigma_array,
    torch::Tensor m_array,
    double rho,
    std::string loss,
    std::string sigma_type,
    int64_t firstnozeroindex,
    bool need_Iset
) {
    bool is_hinge = (loss == "hinge");
    (void)sigma_type;
    (void)firstnozeroindex;

    PAVAStats stats;
    std::vector<Block> blocks = run_refined_original_pava(sigma_array, m_array, rho, loss, &stats);

    int64_t n = sigma_array.size(0);
    auto options = sigma_array.options();
    torch::Tensor res = torch::zeros(n, options);
    auto res_ptr = res.data_ptr<double>();

    std::vector<int64_t> Iset;

    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];

        for (int k = b.start; k < b.end; ++k) {
            res_ptr[k] = b.val;
        }

        if (need_Iset) {
            int offset = is_hinge ? 1 : 0;
            for (int k = b.start; k < b.end - 1; ++k) {
                Iset.push_back(k + offset);
            }

            if (i < blocks.size() - 1) {
                const auto& next_b = blocks[i + 1];
                bool equal = std::abs(b.val - next_b.val) < EQ_TOL;
                if (equal) {
                    Iset.push_back(b.end - 1 + offset);
                }
            }
        }
    }

    return std::make_tuple(res, Iset, stats_to_dict(n, stats));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_PAVA", &run_PAVA, "PAVA solver (C++)");
    m.def("run_PAVA_with_stats", &run_PAVA_with_stats, "PAVA solver with call-count statistics (C++)");
    m.def(
        "run_PAVA_refined_original_with_stats",
        &run_PAVA_refined_original_with_stats,
        "Reference refined PAVA solver with call-count statistics (C++)"
    );
}
