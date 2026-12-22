// Scatter evaluation: one subtask per prediction file emits a tiny JSON
// (metrics + downsampled ROC/PR). The reducer consumes JSONs only — never
// holds all predictions in memory at once. Replaces the previous monolithic
// `evaluation` task that needed 300 GB and still SIGKILLed.

process EVAL_ONE {
    tag "${meta.id}"
    label 'process_eval_scatter'

    conda "${projectDir}/environments/general.yml"
    container "docker.io/konstantinpelz/domainbenchmark-general:1.0.2"

    input:
        // model_params: the model's model_parameters.json (validation
        // operating points), reported beside the realised test rates; [] for
        // a ranking-only prediction (meta.ranking_only, the degree baseline).
        // reference: W-10, the same model's 1:1 parquet when this is a 1:k
        // test set (meta.reference_variant), else [] -- nothing staged.
        tuple val(meta), path(predictions), path(ddi_dir), path(model_params, stageAs: 'model_parameters.json'), path(reference, stageAs: 'reference/*')

    output:
        // One per (model, seed): EVALUATION stages every seed's JSON side by side.
        tuple val(meta), path("per_model/${meta.model}.seed${meta.seed}.json"), emit: metrics

    script:
        // `<split>_sources.csv` carries each test DDI's comma-joined provenance
        // list, which is what turns the predictions into per-source accuracy.
        // DDI_EXTRACTION wrote the file for that split, so eval_one.py treats a
        // missing one as a staging error and fails. A null meta.split (variant
        // not in meta.tests) used to drop the block silently; it is a wiring bug.
        if (!meta.split) {
            error("EVAL_ONE ${meta.id}: no test split for variant '${meta.variant}' of ${meta.db}; per-source metrics would be skipped.")
        }
        def sources_arg = "--sources ${ddi_dir}/${meta.split}_sources.csv"
        // A ranking-only prediction (the degree baseline, W-15) has no
        // model_parameters.json and no operating points; a model always has.
        if (meta.ranking_only && model_params) {
            error("EVAL_ONE ${meta.id}: a ranking-only prediction staged a model_parameters.json.")
        }
        if (!meta.ranking_only && !model_params) {
            error("EVAL_ONE ${meta.id}: no model_parameters.json staged for a model's prediction.")
        }
        def points_arg = meta.ranking_only ? '--ranking_only' : '--model_parameters model_parameters.json'
        def reference_arg = ''
        if (meta.reference_variant) {
            if (!reference || !meta.reference_split) {
                error("EVAL_ONE ${meta.id}: 1:k test set without its 1:1 reference predictions (${meta.reference_variant}).")
            }
            reference_arg = "--reference_predictions ${reference} --reference_variant ${meta.reference_variant} --reference_sources ${ddi_dir}/${meta.reference_split}_sources.csv --variant ${meta.variant}"
        }
        """
        mkdir -p per_model

        eval_one.py \\
            --predictions ${predictions} \\
            --model_name ${meta.model} \\
            ${sources_arg} \\
            ${points_arg} \\
            ${reference_arg} \\
            --seed ${meta.seed} \\
            --out per_model/${meta.model}.seed${meta.seed}.json
        """

    stub:
        """
        mkdir -p per_model
        echo '{}' > per_model/${meta.model}.seed${meta.seed}.json
        """
}


process EVALUATION {
    tag "${meta.id}"
    label 'process_eval'

    conda "${projectDir}/environments/general.yml"
    container "docker.io/konstantinpelz/domainbenchmark-general:1.0.2"

    input:
        // enrichment_jsons: METADATA's observed.json + every ENRICHMENT
        // <model>.enrichment.json of this variant, or [] for no enrichment.
        tuple val(meta), path(database, stageAs: "input_db"), path(per_model_jsons), path(enrichment_jsons, stageAs: 'enrichment/*')

    output:
        tuple val(meta), path('evaluation/'), emit: report

    script:
        // Sorted, not as-received: the argument order reaches MultiQC's JSON
        // output, so it has to be a function of the file names and nothing else.
        def jsons_list = (per_model_jsons instanceof java.util.List ? per_model_jsons : [per_model_jsons])
            .collect { it.toString() }.toSorted().join(' ')
        // One report per (database, test variant): the train and validation
        // splits are shared, only the test set differs.
        def test_split = meta.split ?: 'test'
        def enrichment_list = (enrichment_jsons instanceof java.util.List ? enrichment_jsons : [enrichment_jsons])
            .collect { it.toString() }.toSorted()
        def enrichment_arg = enrichment_list ? "--enrichment ${enrichment_list.join(' ')}" : ''
        // No --mqc_order: a single-dataset report has nothing to order, and
        // passing it anyway put it in this task's hash, so editing the order
        // reran every EVALUATION. COMBINE_EVAL is where it applies.
        //
        // --db_id / --variant travel into source_accuracy.json so COMBINE_EVAL
        // can pool by variant without parsing the run label back apart.
        """
        mkdir -p evaluation

        eval_multiqc.py \\
            --database ${database} \\
            --per_model_metrics ${jsons_list} \\
            --db_name ${meta.run_label ?: meta.id} \\
            --db_id ${meta.db ?: meta.id} \\
            --variant ${meta.variant ?: 'test'} \\
            --test_split ${test_split} \\
            --ppi_score_cutoff ${params.ppi_score_cutoff} \\
            --seeds ${params.seeds.toString().replaceAll(/\s/, '')} \\
            ${enrichment_arg} \\
            ${meta.structure_features ? "--structure_features ${meta.structure_features}" : ''} \\
            ${meta.structure_informed ? "--structure_informed_features ${meta.structure_informed}" : ''} \\
            ${meta.structure_skipped ? "--structure_skipped ${meta.structure_skipped} --structure_masked ${meta.structure_masked}" : ''} \\
            --out_dir evaluation/
        """

    stub:
        """
        # structure_skipped=${meta.structure_skipped ?: ''} structure_masked=${meta.structure_masked ?: ''}
        mkdir -p evaluation
        echo "${meta.id} (${meta.split})" > evaluation/evaluation.html
        """
}


process COMBINE_EVAL {
    tag "${meta.id}"
    label 'process_eval'

    conda "${projectDir}/environments/general.yml"
    container "docker.io/konstantinpelz/domainbenchmark-general:1.0.2"

    input:
        // Every per-DB EVALUATION emits a dir literally named `evaluation/`, so
        // staging them with a shared target collides ("multiple input files for
        // each of the following file names: reports/evaluation"). `stageAs:
        // 'src/?/*'` gives each input its own numbered parent dir while
        // preserving the original `evaluation` name. `ids` runs in parallel with
        // `eval_reports` (same order), letting us symlink each staged dir into
        // `reports/<db_id>/evaluation` -- required by combine_eval.py, which
        // derives db_name from the report dir's parent.
        tuple val(meta), path(eval_reports, stageAs: 'src/?/*'), val(ids)

    output:
        tuple val(meta), path('evaluation/'), emit: combined_report

    script:
        def ids_list = ids instanceof java.util.List ? ids : [ids]
        def ids_bash = ids_list.collect { "'${it}'" }.join(' ')
        // This is the only stage that sees every dataset, so it is where
        // --mqc_order is enforced: a name that matches nothing is a hard failure
        // here, and a dataset the list forgot warns and lands alphabetically.
        def mqc_order_arg = params.mqc_order ? "--mqc_order '${params.mqc_order}'" : ''
        """
        mkdir -p reports
        ids=(${ids_bash})
        n=\${#ids[@]}
        for (( i=1; i<=n; i++ )); do
            db_id="\${ids[\$((i-1))]}"
            mkdir -p "reports/\${db_id}"
            ln -s "../../src/\${i}/evaluation" "reports/\${db_id}/evaluation"
        done

        mkdir -p evaluation

        combine_eval.py \\
            --reports reports/*/evaluation \\
            ${mqc_order_arg} \\
            --out_dir evaluation
        """

    stub:
        def ids_list = ids instanceof java.util.List ? ids : [ids]
        """
        mkdir -p evaluation
        printf '%s\\n' ${ids_list.collect { "'${it}'" }.join(' ')} > evaluation/ddi_report.html
        """
}
