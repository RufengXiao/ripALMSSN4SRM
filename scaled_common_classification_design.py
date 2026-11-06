"""Predeclared common classification candidate with size-scaled support.

No solver, loss, risk or runtime enters generation. Reuses frozen paired
Gaussian/dropout draws at fixed E20, with s=min(d,max(20,n//10)). Statistical
diagnostics never provide the known direction to a fit or AS screening.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import hinge_data_geometry_design as retained

ENERGY=20.
SPARSITY=.7
WEIGHTS=(('superquantile',.85),('esrm',1.),('extremile',2.))
ETA_BY_LOSS={'binary_cross_entropy':.03,'hinge':.1,'smoothed_hinge':.03}
DEVELOPMENT_SEED=1115
PILOT_CASE_ORDER=(9,1,4)
VALIDATION_SIZE=1000


def geometry(n,d):
    if type(n) is not int or n<1 or type(d) is not int or d<20:
        raise ValueError('positive integer n and integer d>=20 required')
    support=min(d,max(20,n//10))
    return dict(n=n,d=d,support_size=support,signal_energy=ENERGY,sparsity=SPARSITY,
        mean_shift_per_signal=math.sqrt(ENERGY/support),
        support_size_rule='min(d,max(20,floor(n/10)))',
        sparse_complexity_proxy=support*math.log(d/support)/n,
        complexity_proxy_is_not_a_runtime_or_recovery_certificate=True)


def generate(n,n_validation,d,seed):
    if type(n_validation) is not int or n_validation<0 or type(seed) is not int or seed<0:
        raise ValueError('nonnegative integer validation size and seed required')
    g=geometry(n,d)
    # The frozen helper's byte-hash routine cannot handle an empty shape.
    # A discarded independent validation draw leaves its training RNG exact;
    # report the requested empty split explicitly without editing that helper.
    X,V,y,v,meta=retained.generate_paired_data(n,max(1,n_validation),d,seed,
        support_size=g['support_size'],signal_energy=ENERGY,sparsity=SPARSITY)
    if n_validation==0:
        V=V[:0].copy();v=v[:0].copy()
        meta.update(n_validation=0,validation_dropout_mask_sha256=hashlib.sha256(b'').hexdigest(),
            validation_unobserved_signal_rows=0,empty_validation_handled_in_new_wrapper=True)
    meta.update(g,family='scaled_common_class_conditional_gaussian',
        generation_accepts_loss_risk_or_method=False,common_X_y_across_losses_and_weights=True,
        independent_validation_rng=True,validation_not_used_to_fit_normalization=True,
        label_generation='balanced Bernoulli prior, then sparse conditional Gaussian feature shifts',
        post_normalization_signal_energy_is_not_exactly_E20=True,
        float32_Gaussian_and_mask_draws_then_float64_arrays=True,
        no_rejection_sampling_of_difficult_rows_or_seeds=True,
        no_known_direction_initialization_or_screening=True,
        final_test_generated=False,paper_protocol_or_default_promotion=False)
    return X,V,y,v,meta


def diagnostics(X,V,y,v,metadata):
    """Train-only lambda and direction derivatives; no optimizer or timing."""
    import torch
    from src.optim.objective import get_weights
    from src.util.data_loader import calculate_l1_reg_max
    n,d=X.shape
    if (geometry(n,d)['support_size']!=metadata['support_size'] or y.shape!=(n,)
            or (metadata['n'],metadata['d'],metadata['n_validation'])!=(n,d,len(v))
            or metadata['signal_energy']!=ENERGY or metadata['sparsity']!=SPARSITY
            or V.ndim!=2 or V.shape[1]!=d or v.shape!=(len(V),)
            or any(a.dtype!=np.float64 or not np.isfinite(a).all() for a in (X,V,y,v))
            or not np.isin(y,(-1.,1.)).all() or not np.isin(v,(-1.,1.)).all()):
        raise ValueError('complete finite data and declared geometry required')
    support=metadata['support_indices']
    direction=np.array([metadata['true_coefficients'][str(j)] for j in support])
    if (len(support)!=metadata['support_size'] or len(set(support))!=len(support)
            or any(not 0<=j<d for j in support) or not np.isfinite(direction).all()):
        raise ValueError('complete unique diagnostic support required')
    def split(features,labels):
        if len(labels)==0:return dict(size=0,available=False)
        score=features[:,support]@direction;margin=labels*score
        slopes={}
        for risk,arg in WEIGHTS:
            alpha=get_weights(risk,arg)(len(labels)).numpy()
            if (not np.isfinite(alpha).all() or np.any(alpha<0) or np.any(np.diff(alpha)<-1e-12)
                    or not np.isclose(alpha.sum(),1.,rtol=1e-10,atol=1e-10)):
                raise RuntimeError('nonconvex or unnormalized declared spectral weights')
            slopes[risk]=float(-np.sort(margin)[::-1]@alpha)
        return dict(size=len(labels),available=True,margin_mean=float(np.mean(margin)),
            margin_sd=float(np.std(margin)),margin_q10=float(np.quantile(margin,.1)),
            margin_q90=float(np.quantile(margin,.9)),zero_margin_fraction=float(np.mean(margin==0)),
            strict_positive_margin_rate=float(np.mean(margin>0)),
            random_tie_accuracy=float(np.mean(margin>0)+.5*np.mean(margin==0)),
            deterministic_zero_positive_accuracy=float(np.mean((score>=0)==(labels>0))),
            hinge_scale_unregularized_zero_direction_slopes=slopes)
    train,validation=split(X,y),split(V,v)
    T,labels=torch.from_numpy(X),torch.from_numpy(y)
    reference=float(torch.max(torch.abs(T.T@labels)))
    directions={};lambdas={};nonzero={}
    norm1=float(np.abs(direction).sum())
    for loss,eta in ETA_BY_LOSS.items():
        c=.5 if loss=='binary_cross_entropy' else 1.
        lam=c*eta*reference;lambdas[loss]=lam
        directions[loss]={risk:n*c*slope+lam*norm1 for risk,slope in
            train['hinge_scale_unregularized_zero_direction_slopes'].items()}
        nonzero[loss]={risk:value<0 for risk,value in directions[loss].items()}
    return dict(lambda_ref_hinge=reference,
        legacy_upper_hinge={risk:float(calculate_l1_reg_max(T,labels,risk,arg,'hinge'))
            for risk,arg in WEIGHTS},
        lambda_by_loss=lambdas,eta_by_loss=dict(ETA_BY_LOSS),
        oracle_train_margin=train,oracle_validation_margin=validation,
        training_regularized_zero_direction_derivative=directions,
        negative_direction_suffices_to_rule_out_zero_optimum=nonzero,
        nonnegative_direction_not_a_zero_optimum_certificate=True,
        diagnostic_direction_never_given_to_optimizer_or_sieving=True,
        zero_fraction_train=float(np.mean(X==0)),
        all_zero_train_rows=int(np.all(X==0,axis=1).sum()),
        all_zero_validation_rows=int(np.all(V==0,axis=1).sum()),
        label_positive_train=float(np.mean(y>0)),
        label_positive_validation=float(np.mean(v>0)) if len(v) else None,
        validation_split_not_used_for_lambda_or_regularized_training_certificate=True,
        evaluation_split='validation',test_generated=False,optimizer_fits=0)


def source_hashes():
    return {str(Path(p).resolve()):hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (__file__,retained.__file__)}


def protocol():
    return dict(schema='scaled_common_E20_candidate_v1',generator_source_hashes=source_hashes(),
        proposed_family='masked class-conditional Gaussian shift with row L2 normalization',
        all_nine_geometries=[dict(case=k,**geometry(250*k,5000*k)) for k in range(1,10)],
        initial_pilot_cases_in_order=list(PILOT_CASE_ORDER),development_seeds=[DEVELOPMENT_SEED],
        n_validation=VALIDATION_SIZE,eta_by_loss=dict(ETA_BY_LOSS),risks=list(WEIGHTS),
        initial_pilot_fits=27,initial_pilot_methods=['ALM_with_frozen_CSR_candidate'],
        initial_pilot_not_ALM_ADMM_speed_comparison=True,
        final_comparison_requires_identical_data_and_targets_for_ALM_and_ADMM=True,
        final_comparison_and_independent_test_not_started=True,
        original_Tol=1e-5,original_objtol=1e-7,original_ALM_max_iter=350,threads=8,
        original_SSN_acceptance_budgets_and_native_parameter_updates_unchanged=True,
        per_fit_process_limit_seconds=600.,all_27_declared_outcomes_required=True,
        strict_KKT_native_objtol_cap_and_timeout_reported_separately=True,
        mandatory_statistical_checks=['actual regularized training direction derivatives',
            'saved-model objective recomputation','nonzero fitted solution and support statistics',
            'independent validation spectral risk relative to zero','validation accuracy'],
        retained_stress_evidence=['fixed-support200 E8/E20','older small-support pressure runs'],
        data_rule_predeclared_before_this_seed_model_fits=True,
        data_rule_not_chosen_by_ALM_ADMM_winner_or_fastest_seed=True,
        oracle_direction_not_an_initialization_or_AS_screening_input=True,
        default_solver_or_AS_strategy_changed=False,automatic_paper_promotion=False,
        all_case_runtime_or_generality_claim=False,scientific_fits_launched_by_plan_writer=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    if args.plan.exists():parser.error('fresh plan required; never overwrite')
    result=protocol()
    with args.plan.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print('SCALED_COMMON_PLAN_WRITTEN_NO_DATA_OR_FITS',str(args.plan),flush=True)


if __name__=='__main__':main()
