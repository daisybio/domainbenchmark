//
// Subworkflow with functionality specific to the daisybio/domainbenchmark pipeline
//

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT FUNCTIONS / MODULES / SUBWORKFLOWS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

include { UTILS_NFSCHEMA_PLUGIN     } from '../../nf-core/utils_nfschema_plugin'
include { paramsSummaryMap          } from 'plugin/nf-schema'
include { completionEmail           } from '../../nf-core/utils_nfcore_pipeline'
include { completionSummary         } from '../../nf-core/utils_nfcore_pipeline'
include { UTILS_NFCORE_PIPELINE     } from '../../nf-core/utils_nfcore_pipeline'
include { UTILS_NEXTFLOW_PIPELINE   } from '../../nf-core/utils_nextflow_pipeline'

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    SUBWORKFLOW TO INITIALISE PIPELINE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow PIPELINE_INITIALISATION {

    take:
    version           // boolean: Display version and exit
    validate_params   // boolean: Boolean whether to validate parameters against the schema at runtime
    monochrome_logs   // boolean: Do not use coloured log outputs
    nextflow_cli_args //   array: List of positional nextflow CLI args
    outdir            //  string: The output directory where the results will be saved
    input             //  string: Path to input samplesheet
    help              // boolean: Display help message and exit
    help_full         // boolean: Show the full help message
    show_hidden       // boolean: Show hidden parameters in the help message

    main:

    //
    // Print version and exit if required and dump pipeline parameters to JSON file
    //
    UTILS_NEXTFLOW_PIPELINE (
        version,
        true,
        outdir,
        workflow.profile.tokenize(',').intersect(['conda', 'mamba']).size() >= 1
    )

    //
    // Validate parameters and generate parameter summary to stdout
    //

    def before_text = ""
    def after_text = ""
    if (monochrome_logs) {
        before_text = before_text.replaceAll(/\033\[[0-9;]*m/, '')
    }

    command = "nextflow run ${workflow.manifest.name} -profile <docker/singularity/.../institute> --input samplesheet.csv --outdir <OUTDIR>"

    checkListParamsNotBoolean()
    parseSeeds(params.seeds)
    UTILS_NFSCHEMA_PLUGIN (
        workflow,
        validate_params,
        null,
        help,
        help_full,
        show_hidden,
        before_text,
        after_text,
        command
    )

    //
    // Check config provided to the pipeline
    //
    UTILS_NFCORE_PIPELINE (
        nextflow_cli_args
    )

    //
    // Custom tests
    //
    if (params.input) {
        def input_path = file(params.input, checkIfExists: true)
        def datasets

        if (input_path.isDirectory()) {
            // Directory mode: `--input databases/` as published by
            // daisybio/domainsplit. Every immediate subdirectory holding a
            // train.sqlite3 is a dataset, named after the directory.
            def dataset_dirs = input_path
                .listFiles()
                .findAll { it.isDirectory() && it.resolve('train.sqlite3').exists() }
                .sort { it.getName() }

            if (!dataset_dirs) {
                error("No dataset directories containing train.sqlite3 found under ${input_path}")
            }

            datasets = dataset_dirs.collect { dir -> datasetTuple(dir.getName(), dir) }
        } else {
            // Read eagerly rather than through a channel: the checks below need
            // every row at once, and they have to fail at launch -- not after
            // the models have trained.
            //
            // `assets/schema_input.json` is deliberately not wired into the
            // `input` schema entry: `--input` may also be a directory, which a
            // samplesheet schema would reject, and relative `db_path`s resolve
            // against projectDir here but against launchDir in nf-schema.
            datasets = input_path.splitCsv(header: true).withIndex().collect { row, i ->
                def where = "Samplesheet ${input_path}, row ${i + 2}"
                if (!row.db_path?.trim()) {
                    error("${where}: db_path is empty or the column is missing.")
                }
                if (row.id != null && !(row.id ==~ /\S+/)) {
                    error("${where}: id '${row.id}' must be a non-empty string with no spaces.")
                }
                def db_path = row.db_path.startsWith('/')
                    ? file(row.db_path, checkIfExists: true)
                    : file("${workflow.projectDir}/${row.db_path}", checkIfExists: true)
                if (!db_path.isDirectory()) {
                    error("${where}: db_path ${db_path} is not a directory.")
                }
                datasetTuple(row.id ?: db_path.getName(), db_path)
            }
        }

        validateDatasets(datasets)
        validateModelParams()
        validateDomainsplitOutputs(datasets)
        db_ch = Channel.fromList(datasets)
    } else {
        error "No input provided: set --input <samplesheet.csv|databases/>"
    }

    emit:
    db_ch = db_ch
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    SUBWORKFLOW FOR PIPELINE COMPLETION
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow PIPELINE_COMPLETION {

    take:
    email           //  string: email address
    email_on_fail   //  string: email address sent on pipeline failure
    plaintext_email // boolean: Send plain-text email instead of HTML
    outdir          //    path: Path to output directory where results will be published
    monochrome_logs // boolean: Disable ANSI colour codes in log output
    multiqc_report  //  string: Path to MultiQC report

    main:
    summary_params = paramsSummaryMap(workflow, parameters_schema: "nextflow_schema.json")
    def multiqc_reports = multiqc_report.toList()

    //
    // Completion email and summary
    //
    workflow.onComplete {
        if (email || email_on_fail) {
            completionEmail(
                summary_params,
                email,
                email_on_fail,
                plaintext_email,
                outdir,
                monochrome_logs,
                multiqc_reports.getVal(),
            )
        }

        completionSummary(monochrome_logs)

    }

    workflow.onError {
        log.error "Pipeline failed. Please refer to troubleshooting docs for common issues: https://nf-co.re/docs/running/troubleshooting"
    }
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

//
// Discover the sqlite splits inside one database directory.
//
// daisybio/domainsplit publishes `databases/<dataset>/<split>.sqlite3` with
// `train`, `validation`, and one or more `test*` splits: `test` for a dataset
// whose test set comes from BUILD_EXTERNAL_TEST, `test_<variant>`
// splits (currently `test_matched_1_1`/`test_uniform_1_1` + `test_uniform_1_10`) for one with an internal test set. Each test split is
// benchmarked separately against the same trained models.
//
// Returns [ splits, tests ]:
//   splits — ordered split names, i.e. the sqlite stems
//   tests  — variant -> split name (`test_1_10` -> `1_10`, `test` -> `test`)
//
def discoverSplits(db_dir) {
    def names = db_dir.list().findAll { it.endsWith('.sqlite3') }.collect { it - '.sqlite3' }

    ['train', 'validation'].each { required ->
        if (!names.contains(required)) {
            error("Database directory ${db_dir} is missing ${required}.sqlite3 (found: ${names.sort().join(', ')})")
        }
    }

    def test_splits = names.findAll { it == 'test' || it.startsWith('test_') }.sort()
    if (!test_splits) {
        error("Database directory ${db_dir} contains no test*.sqlite3 split (found: ${names.sort().join(', ')})")
    }

    def tests = test_splits.collectEntries { split ->
        [ (split == 'test' ? 'test' : split - 'test_'), split ]
    }

    return [ ['train', 'validation'] + test_splits, tests ]
}

//
// Build the (meta, db_path) tuple for one database directory.
//
def datasetTuple(id, db_dir) {
    def (splits, tests) = discoverSplits(db_dir)
    return tuple([ id: id, db: id, splits: splits, tests: tests ], db_dir)
}

//
// Accept either a List or a comma-separated String. Filter out blanks and the
// sentinel 'none' so callers can disable a list cleanly with
// `--graph_models none`. `--graph_models ''` (or a bare `--graph_models`)
// arrives as Boolean true, not as an empty string, and is rejected here;
// validateModelParams() names the parameter first.
//
def csvToList(s) {
    if (s instanceof Boolean) {
        error("A list parameter arrived as Boolean ${s}: it was given without a value (or as ''). Disable a list with 'none'.")
    }
    def items = s instanceof List ? s : (s ? s.tokenize(',') : [])
    items*.trim().findAll { it && it.toLowerCase() != 'none' }
}

//
// `--seeds 42,43` -> [42, 43], in the order given. The first one is the
// primary seed: graph models, ENRICHMENT, seed-free feature encoders and the
// report's curves / pairwise tests use it. A String from the CLI or an Integer
// from a -params-file (`seeds: 42`). Fails naming the bad token on a bare
// `--seeds` (Boolean), an empty token, a non-integer (`none` included), a
// value outside 0..2^31-1 (numpy rejects negatives late) or a repeat.
//
def parseSeeds(s) {
    if (s instanceof Boolean || s == null) {
        error("--seeds arrived without a value (or as ''). Give a comma list of integers, e.g. --seeds 42,43.")
    }
    def tokens = s.toString().split(',', -1)*.trim()
    def seeds = tokens.collect { t ->
        if (!(t ==~ /\d+/) || t.toBigInteger() > Integer.MAX_VALUE) {
            error("--seeds '${s}': '${t}' is not an integer in 0..${Integer.MAX_VALUE}. Give a comma list, e.g. --seeds 42,43.")
        }
        t.toInteger()
    }
    def repeated = seeds.countBy { seed -> seed }.findAll { _seed, n -> n > 1 }.keySet()
    if (repeated) {
        error("--seeds '${s}': seed ${repeated.join(', ')} given more than once.")
    }
    seeds
}

//
// A database with an internal test set produces one run per test variant (`random_uniform_1_1`,
// `random_uniform_1_10`); one with a single `test` keeps its bare name. The label
// identifies the run everywhere downstream -- process tags, the evaluation
// directory, and the entry in the combined cross-database report.
//
def runLabel(db_id, variant) {
    variant == 'test' ? "${db_id}".toString() : "${db_id}_${variant}".toString()
}

//
// Class ratio [a, b] of a variant: its trailing `<a>_<b>` (`uniform_1_10` ->
// [1, 10], bare `1_1` -> [1, 1]), or null (`test`, `balanced`). Same rule as
// combine_eval._RATIO; change both together.
//
def variantRatio(variant) {
    def m = (variant =~ /(?:^|_)(\d+)_(\d+)$/)
    m.find() ? [m.group(1).toLong(), m.group(2).toLong()] : null
}

//
// W-10: the 1:1 variant a 1:k (k > 1) variant of the same database is compared
// against (same trained model, both test sets). null for a variant that is not
// a 1:k target, or whose database has no 1:1 variant. Two 1:1 variants next to
// a target are rejected at launch by validateDatasets().
//
def referenceVariant(variant, tests) {
    def r = variantRatio(variant)
    if (!r || r[0] != 1 || r[1] <= 1) {
        return null
    }
    def refs = tests.keySet().findAll { variantRatio(it) == [1L, 1L] }.sort()
    refs.size() == 1 ? refs[0] : null
}

//
// Structure features left after --machine_learning_models / --skip: the same
// rule PER_DB_BENCHMARK applies (none without an enabled ML model).
//
def enabledStructureFeatures() {
    def skip = csvToList(params.skip)
    def any_ml = csvToList(params.machine_learning_models).any { !skip.contains(it) }
    any_ml ? csvToList(params.machine_learning_features_structure).findAll { !skip.contains(it) } : []
}

//
// A run-level path param that defaults to a sibling of the databases/
// directory domainsplit publishes (like --embeddings): `none` -> null, set ->
// that path, unset -> `<input>/../<relative>`. Fails when the path does not
// exist or cannot be derived (samplesheet input).
//
def domainsplitSibling(name, relative, remedy) {
    def v = params[name]
    if (v instanceof Boolean) {
        error("--${name} arrived without a value (or as ''). ${remedy}")
    }
    if (v && v.toString().toLowerCase() == 'none') {
        return null
    }
    if (v) {
        return file(v.toString(), checkIfExists: true)
    }
    def input_path = params.input ? file(params.input) : null
    if (!input_path || !input_path.isDirectory()) {
        error("--${name} is not set, and it can only be derived from a directory --input " +
              "(a samplesheet's rows can point at several runs). ${remedy}")
    }
    def candidate = input_path.getParent() / relative
    if (!candidate.exists()) {
        error("--${name} is not set and ${candidate} (beside --input) does not exist. ${remedy}")
    }
    candidate
}

//
// domainsplit's metadata/ directory (one <method>/ subfolder per database), or
// null with --metadata none. Enrichment is on by default.
//
def metadataDir() {
    domainsplitSibling('metadata', 'metadata',
        "Set --metadata to domainsplit's results/metadata/, or --metadata none to run without enrichment.")
}

//
// Splits whose structures domainsplit's coverage guard masked entirely
// (action `masked_all` in reports/structure_coverage_balance.tsv), as
// [masked: [method: [split, ...]], seen: [method: [split, ...]]]. Read only
// when structure features or enrichment are on; empty with
// --structure_coverage none (a domainsplit run without the guard).
//
def structureCoverage() {
    if (!enabledStructureFeatures() && metadataDir() == null) {
        return [masked: [:], seen: [:], table: null]
    }
    def tsv = domainsplitSibling('structure_coverage', 'reports/structure_coverage_balance.tsv',
        "Set --structure_coverage to domainsplit's reports/structure_coverage_balance.tsv, or " +
        "--structure_coverage none for a domainsplit run without the coverage guard (nothing is masked).")
    if (tsv == null) {
        return [masked: [:], seen: [:], table: null]
    }
    def lines = tsv.readLines().findAll { it.trim() }
    def header = lines ? lines[0].split('\t', -1)*.trim() : []
    def col = ['method', 'split', 'action'].collectEntries { [(it): header.indexOf(it)] }
    if (col.values().any { it < 0 }) {
        error("${tsv} is not a tab-separated table with columns method, split, action (header: ${header}).")
    }
    def masked = [:]
    def seen = [:]
    lines.drop(1).each { line ->
        def f = line.split('\t', -1)*.trim()
        def (method, split, action) = [f[col.method], f[col.split], f[col.action]]
        seen.get(method, [] as Set) << split
        if (action == 'masked_all') {
            masked.get(method, [] as Set) << split
        }
    }
    [masked: masked, seen: seen, table: tsv]
}

//
// Where the structure features of one database run, from the masked splits of
// its method. Train or validation masked, or every test split masked: no
// structure combo runs for the database (`skipped: 'database'`). Otherwise the
// structure combos train and are scored on the unmasked test splits only.
//
def structurePlan(meta, masked_by_method) {
    def masked = (masked_by_method[meta.id] ?: []) as Set
    def masked_tests = meta.tests.findAll { _v, split -> masked.contains(split) }
    def dropped = masked.contains('train') || masked.contains('validation') ||
        (meta.tests && masked_tests.size() == meta.tests.size())
    [
        masked : masked.toSorted(),
        dropped: dropped,
        tests  : dropped ? [:] : meta.tests.findAll { _v, split -> !masked.contains(split) },
        splits : dropped ? [] : (meta.splits ?: ['test']).findAll { !masked.contains(it) },
    ]
}

//
// Launch-time checks of the metadata directory and the coverage table against
// the dataset list: each database needs metadata/<id>/{domain,ddi}_metadata.csv
// and a coverage row for each of its splits (another run's table would mask
// the wrong splits).
//
def validateDomainsplitOutputs(datasets) {
    def md = metadataDir()
    if (md != null) {
        if ((md / 'domain_metadata.csv').exists()) {
            error("${md} holds domain_metadata.csv directly. Since domainsplit's per-method export, " +
                  "--metadata is the directory with one <database id>/ subfolder per database " +
                  "(domainsplit's results/metadata/).")
        }
        datasets.each { ds ->
            def missing = ['domain_metadata.csv', 'ddi_metadata.csv'].findAll { !(md / ds[0].id / it).exists() }
            if (missing) {
                error("Database ${ds[0].id}: ${md}/${ds[0].id}/ lacks ${missing.join(', ')}. The metadata " +
                      "subfolder is matched by dataset id, which must equal domainsplit's method name. " +
                      "--metadata none runs without enrichment.")
            }
        }
        log.info("[metadata] enrichment from ${md}/<database>/")
    }
    def cov = structureCoverage()
    // A given table must cover every split (a truncated one would mask nothing).
    if (cov.table != null) {
        datasets.each { ds ->
            def meta = ds[0]
            def unseen = (meta.splits ?: []).findAll { !(cov.seen[meta.id] ?: []).contains(it) }
            if (unseen) {
                error("The structure coverage table has no row for database ${meta.id}, split(s) " +
                      "${unseen.join(', ')}: is it from another domainsplit run?")
            }
            def plan = structurePlan(meta, cov.masked)
            if (plan.masked) {
                def what = enabledStructureFeatures()
                    ? (plan.dropped ? 'no structure combo runs'
                                    : "structure combos skip ${meta.tests.findAll { !plan.tests.containsKey(it.key) }.values().join(', ')}")
                    : 'no structure features enabled'
                log.info("[structure] ${meta.id}: masked_all in ${plan.masked.join(', ')} -> ${what}" +
                         (md != null ? '; af_* metadata columns unused there' : ''))
            }
        }
    }
}

//
// Launch-time checks over the whole dataset list.
//
// Every one of these used to surface late or not at all: two samplesheet rows
// with one id merged their `<feature>__<split>.h5` files under one key, two
// datasets sharing a run label (`random` + `test_1_1` next to a database
// named `random_1_1`) collided in COMBINE_EVAL's staging and one of them
// vanished from the combined report, and an `--mqc_order` typo was only caught
// by COMBINE_EVAL -- the last task of the run, after every model had trained.
//
def validateDatasets(datasets) {
    // Ids and split names are interpolated unquoted into task scripts and
    // publish paths: `$(...)`, quotes or `../` in a directory name or a
    // samplesheet id would execute or escape. Same rule for both input forms.
    datasets.each { ds ->
        def meta = ds[0]
        if (!(meta.id ==~ /[A-Za-z0-9][A-Za-z0-9_.-]*/)) {
            error("Dataset id '${meta.id}' (from ${ds[1]}) may contain only letters, digits, '_', '.' and '-', and must start with a letter or digit.")
        }
        def bad_splits = meta.splits.findAll { !(it ==~ /[A-Za-z0-9_]+/) }
        if (bad_splits) {
            error("Database ${ds[1]} has split file name(s) ${bad_splits.collect { it + '.sqlite3' }.join(', ')}; split names may contain only letters, digits and '_'.")
        }
        // W-10 pairs each 1:k test set with the database's 1:1 one; with two
        // 1:1 sets there is no single reference to compare against.
        def variants = meta.tests.keySet()
        def ones = variants.findAll { variantRatio(it) == [1L, 1L] }.sort()
        def targets = variants.findAll { def r = variantRatio(it); r && r[0] == 1L && r[1] > 1L }.sort()
        if (ones.size() > 1 && targets) {
            error("Database ${ds[1]} has ${ones.size()} 1:1 test sets (${ones.collect { 'test_' + it + '.sqlite3' }.join(', ')}) next to 1:k test set(s) ${targets.collect { 'test_' + it + '.sqlite3' }.join(', ')}; the 1:1 -> 1:k comparison needs exactly one 1:1 set.")
        }
    }

    def ids = datasets.collect { it[0].id }
    def dup_ids = ids.countBy { it }.findAll { _id, n -> n > 1 }.keySet().sort()
    if (dup_ids) {
        error("Duplicate dataset id(s): ${dup_ids.join(', ')}. Every database needs its own id.")
    }

    def labels = datasets.collectMany { ds ->
        def meta = ds[0]
        meta.tests.keySet().collect { variant -> [runLabel(meta.id, variant), "${meta.id}/${variant}"] }
    }
    def clashes = labels.groupBy { it[0] }.findAll { _label, owners -> owners.size() > 1 }
    if (clashes) {
        def detail = clashes.collect { label, owners -> "'${label}' (${owners*.get(1).join(' and ')})" }
        error("Run label collision: ${detail.sort().join('; ')}. Rename one of the databases.")
    }

    // Same normalisation as eval_multiqc_functions.parse_dataset_order: split
    // on commas, trim, drop empties.
    def requested = params.mqc_order ? params.mqc_order.toString().tokenize(',')*.trim().findAll { it } : []
    def repeated = requested.countBy { it }.findAll { _name, n -> n > 1 }.keySet().sort()
    if (repeated) {
        error("--mqc_order names dataset(s) more than once: ${repeated.join(', ')}.")
    }
    def known = labels.collect { it[0] }
    def unknown = requested.findAll { !known.contains(it) }
    if (unknown) {
        error(
            "--mqc_order names dataset(s) that do not exist: ${unknown.join(', ')}. " +
            "Available: ${known.sort().join(', ')}."
        )
    }
}

//
// Every model, feature and --skip name must refer to something that exists.
// csvToList used to accept any token, so `--machine_learning_models
// random_forrest` silently trained nothing and the run "succeeded" without a
// report.
//
//
// Parameterised variants of feature encoders: feature name -> [module, params].
//
def featureVariants() {
    new groovy.json.JsonSlurper().parse(file("${workflow.projectDir}/assets/feature_variants.json").toFile()) as Map
}

// Runs before schema validation: nf-schema would otherwise reject the Boolean
// against `"type": "string"` without saying that '' is the cause.
def checkListParamsNotBoolean() {
    def list_params = ['machine_learning_models', 'graph_models', 'machine_learning_features',
                       'machine_learning_features_structure', 'published_features', 'structure_informed_features',
                       'large_features', 'skip']
    def boolean_lists = list_params.findAll { params[it] instanceof Boolean }
    if (boolean_lists) {
        error(
            "${boolean_lists.collect { '--' + it }.join(', ')} arrived as Boolean, i.e. without a value " +
            "or as '' (Nextflow reads both as true). Disable a list with 'none', e.g. --${boolean_lists[0]} none."
        )
    }
}

def validateModelParams() {
    def ml_known  = ['neural_network', 'random_forest', 'svm']
    def ml_models = csvToList(params.machine_learning_models)
    def bad_ml    = ml_models.findAll { !ml_known.contains(it) }
    if (bad_ml) {
        error("Unknown machine_learning_models: ${bad_ml.join(', ')}. Known: ${ml_known.join(', ')}.")
    }

    // Keys the ML scripts read from assets/<Model>.json. Some are read only at
    // refit, after the whole grid search (neural_network.py: retrain_epochs),
    // so a missing one used to cost the search before it surfaced.
    def ml_json  = [neural_network: 'NeuralNetwork', random_forest: 'RandomForest', svm: 'SVM']
    def required = ['model_parameters', 'search_parameters.models_to_evaluate',
                    'search_parameters.balance_positive_and_negative_interactions_opt_set']
    def nn_extra = ['device', 'jobs', 'search_parameters.grid_search_epochs', 'search_parameters.retrain_epochs']
    ml_models.findAll { !csvToList(params.skip).contains(it) }.each { model ->
        def json = file("${params.modeljson}/${ml_json[model]}.json")
        if (!json.exists()) {
            error("machine_learning_models names ${model}, but ${json} does not exist.")
        }
        def config  = new groovy.json.JsonSlurper().parse(json.toFile())
        def keys    = required + (model == 'neural_network' ? nn_extra : [])
        def missing = keys.findAll { key ->
            key.tokenize('.').inject(config) { node, k -> node instanceof Map ? node[k] : null } == null
        }
        if (missing) {
            error("${json} lacks key(s) ${missing.join(', ')}, which ${model} reads during training.")
        }
    }

    def graph_models = csvToList(params.graph_models)
    def bad_graph    = graph_models.findAll { !file("${params.modeljson}/${it}.json").exists() }
    if (bad_graph) {
        error("Unknown graph_models: ${bad_graph.join(', ')} (no <name>.json under ${params.modeljson}).")
    }

    def features  = csvToList(params.machine_learning_features)
    def published = csvToList(params.published_features)
    def bad_feat  = features.findAll {
        !published.contains(it) && !file("${workflow.projectDir}/bin/features/${it}.py").exists()
    }
    if (bad_feat) {
        error(
            "Unknown machine_learning_features: ${bad_feat.join(', ')}. An extracted feature " +
            "needs bin/features/<name>.py; a published one must be listed in published_features."
        )
    }

    // Marks published embeddings that saw the structure (kept out of `_all_seq`);
    // a name that is not published would silently mark nothing.
    def bad_informed = csvToList(params.structure_informed_features).findAll { !published.contains(it) }
    if (bad_informed) {
        error(
            "structure_informed_features lists ${bad_informed.join(', ')}, which is not in " +
            "published_features (${published.join(', ') ?: 'empty'}). It may only mark published " +
            "embeddings; drop the name, or pass --structure_informed_features none."
        )
    }

    // A structure feature is an encoder module or a variant of one
    // (assets/feature_variants.json).
    def structure = csvToList(params.machine_learning_features_structure)
    def variants  = featureVariants()
    def bad_struct = structure.findAll {
        def module = variants[it]?.module ?: it
        !file("${workflow.projectDir}/bin/features/${module}.py").exists()
    }
    if (bad_struct) {
        error(
            "Unknown machine_learning_features_structure: ${bad_struct.join(', ')}. A structure " +
            "feature needs bin/features/<name>.py or an entry in assets/feature_variants.json."
        )
    }
    def both = structure.findAll { features.contains(it) }
    if (both) {
        error("Listed in both machine_learning_features and machine_learning_features_structure: ${both.join(', ')}.")
    }
    // A repeated token used to pass here and die late in NN/RF staging with
    // `input file name collision`.
    def repeated = (features + structure).countBy { it }.findAll { _f, n -> n > 1 }.keySet().sort()
    if (repeated) {
        error("Feature(s) listed more than once: ${repeated.join(', ')}.")
    }
    // A structure encoder needs --structures and the SASA cache, which only
    // machine_learning_features_structure wires up.
    def misplaced = features.findAll {
        def py = file("${workflow.projectDir}/bin/features/${it}.py")
        py.exists() && py.text.contains('make_extractor(')
    }
    if (misplaced) {
        error(
            "machine_learning_features lists structure encoder(s) ${misplaced.join(', ')}; " +
            "move them to machine_learning_features_structure."
        )
    }

    def skippable = features + structure + ml_models + graph_models
    def bad_skip  = csvToList(params.skip).findAll { !skippable.contains(it) }
    if (bad_skip) {
        error("--skip names nothing that would run: ${bad_skip.join(', ')}. Skippable: ${skippable.join(', ')}.")
    }
}
