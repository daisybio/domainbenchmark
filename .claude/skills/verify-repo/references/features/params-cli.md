# Numeric params on the command line

Moved verbatim from CLAUDE.md (lines 145-159 of the 2026-12-13 version) when AGENTS.md became the single instruction file. Read this before changing the area.

### Numeric params on the command line

`main.nf` opens with a typed `params { }` block declaring `ppi_score_cutoff: Integer`, `min_embedding_coverage: Float`, `allow_cpu_ml: Boolean`, plus the nf-core boolean flags (`validate_params`, `monochrome_logs`, `plaintext_email`, `help_full`, `show_hidden`, `version`) — **types only**; the defaults stay in `nextflow.config`. The boolean flags are there because `--validate_params false` otherwise arrives as the String `"false"`, which is truthy, and left validation on (verified). `help` stays undeclared: it is a string-or-boolean union. So does `seeds`: a comma list arrives as a String anyway, `seeds: 42` in a `-params-file` is an Integer, and `parseSeeds()` takes both (the schema types it `["string", "integer"]`).

It is there because Nextflow's v2 (strict) parser, the default since 26.x, stopped inferring types for command-line parameters. `--ppi_score_cutoff 900` arrives as the String `"900"` and nf-schema rejects it against `"type": "integer"` with `Value is [string] but should be [integer]`. A typed declaration makes Nextflow coerce before validation. Add any new numeric or boolean param here, or it cannot be overridden from the CLI.

Two things that look like the fix and are not, both tested:

- `validation.lenientMode = true` only widens the *other* direction — it lets an integer satisfy a `string` type. The option is read (`Set 'validation.lenientMode' to true` in the log) and the run still fails.
- `NXF_SYNTAX_PARSER=v1` does restore type inference, by reverting to the retired parser. Not a fix, a postponement.

Use `Float`, not `Double`/`BigDecimal`/`Number`: those reject the String outright (`Parameter 'f' with type Double cannot be assigned to 0.8 [String]`) instead of coercing it. A `-params-file` (YAML/JSON) preserves types on its own and never needed any of this.

**Only the entry script's declarations count.** A `params { }` block inside an included script is ignored, so a pipeline that embeds this one as a subworkflow would have to repeat the declarations in its own `main.nf`. The same fix is in `daisybio/domainsplit` and `ppi-splitting-pipeline`; domainsplit has to declare the ppi-splitting params it inherits through `includeConfig` for exactly this reason.

