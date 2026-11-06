# Internal Experiment Runners

These versioned modules implement the three public experiment stages and their
audits. They are intentionally separated from the repository root so the
public interface remains the three scripts below:

- `../Test1_SynData.py`
- `../Test2_RealData.py`
- `../Test3_AS_Warm.py`

Invoke those public scripts. They set the package and `scripts/` import paths,
preserve the frozen source manifests, and write checkpointed outputs.
