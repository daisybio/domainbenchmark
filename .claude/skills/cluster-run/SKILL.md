---
name: cluster-run
description: Prepare a Slurm run of this pipeline on the cluster and evaluate it afterwards. I submit the job myself.
disable-model-invocation: true
argument-hint: "[run-name] [profile or params file]"
---
1. Check where you are (`hostname`, `sinfo -s`). On the laptop: prepare the files, commit them, and tell me what to pull on the cluster.
2. Create runs/<YYYY-MM-DD>-$ARGUMENTS/ with run.sbatch, the params file and RUN.md (git commit, container digests, params, seed, input data snapshot, expected result range from SPEC.md).
3. Show me the exact `sbatch` command and stop. sbatch is blocked for you on purpose.
4. When I say the job finished: `sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ExitCode`, errors from .nextflow.log, trace.txt resource use, then the verify-repo checks on the outputs and a comparison with benchmarks/baseline.json.
5. Append the results to EVIDENCE.md and RUN.md. A result outside the expected range means: investigate (leakage, wrong model, wrong data) before reporting it as a finding.
