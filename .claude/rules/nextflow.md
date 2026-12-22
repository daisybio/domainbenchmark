---
paths: ["**/*.nf", "conf/**", "nextflow.config"]
---
# Nextflow conventions
- Every process gets a `stub:` block so `-stub-run` exercises the wiring.
- Pin container images by digest or exact tag in config, never `latest`.
- Outputs must be deterministic for the same inputs and seed, so `-resume` and reruns converge.
- Resource requests live in conf/, not in process bodies.
