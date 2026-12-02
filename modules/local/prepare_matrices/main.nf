process PREPARE_MATRICES {
    tag "${meta.db}_${meta.combo_id}"
    label 'process_medium'

    conda "${projectDir}/environments/general.yml"
    container "docker.io/konstantinpelz/domainbenchmark-general:1.0.2"

    input:
        tuple val(meta), path('DDI'), path('features/*')
        val train_balances
        val val_balances

    output:
        tuple val(meta), path('DDI'), path('matrices'), emit: data

    script:
        def modes = { values -> values.collect { it ? 'downsample' : 'full' }.join(' ') }
        """
        prepare_matrices.py \\
            --features ${meta.features.join(' ')} \\
            --seeds ${meta.seeds.join(' ')} \\
            --test-splits ${meta.tests.values().join(' ')} \\
            --train-modes ${modes.call(train_balances)} \\
            --validation-modes ${modes.call(val_balances)}
        """

    stub:
        """
        mkdir -p matrices
        """
}
