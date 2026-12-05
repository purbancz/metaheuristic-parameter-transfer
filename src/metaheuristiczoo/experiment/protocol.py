import os

NO_OF_RUNS = 30
NUMBER_OF_VARIABLES = 1000
###
G_SOLUTIONS_SIZE = 100
# CEC convention
EVALUATIONS_PER_DIMENSION = 10_000
G_MAX_EVALUATIONS = EVALUATIONS_PER_DIMENSION * NUMBER_OF_VARIABLES
###
BASE_SEED = 42
BENCHMARK_BASE_SEED = 42
###
# Where the result files are: MZOO_RESULTS_DIR if set (e.g. the dataset's experiment_results/), else
# experiment_results/ in the working directory. The analysis tables of the main comparison are read from and
# written to MZOO_ANALYSIS_DIR if set, else <results>/analysis/transfer.
RESULTS_DIR = os.environ.get('MZOO_RESULTS_DIR') or 'experiment_results'
ANALYSIS_DIR = os.environ.get('MZOO_ANALYSIS_DIR') or os.path.join(RESULTS_DIR, 'analysis', 'transfer')
