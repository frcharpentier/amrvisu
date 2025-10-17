AMR_REP_TRAINING = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/alignments/split/training"
AMR_REP_DEV      = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/alignments/split/dev"
AMR_REP_TEST     = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/alignments/split/test"

SNT_REP_TRAINING = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/amrs/split/training"
SNT_REP_DEV      = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/amrs/split/dev"
SNT_REP_TEST     = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/amrs/split/test"

AMR_REP = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/alignments/unsplit"
SNT_REP = "../../visuAMR/AMR_de_chez_LDC/LDC_2020_T02/data/amrs/unsplit"

PREFIXE_ALIGNEMENTS = "../alignement_AMR/leamr/data-release/alignments/ldc+little_prince."
AMR_UMR_91_ROLESETS_XML = "AMR-UMR-91-rolesets.xml"
PROPBANK_DIRECTORY = "../../visuAMR/propbank-frames"

PROPBANK_TO_VERBATLAS = "../VerbAtlas-1.1.0/VerbAtlas-1.1.0/pb2va.tsv"
UMR_91_ROLESETS = "./UMR_91_rolesets.tsv"



    
def transfo_to_filenames(transfo, QscalK):
    implemented = {"roberta": "minbert://roberta-base",
                   "robertaBase": "minbert://roberta-base",
                   "robertaLarge": "minbert://roberta-large",
                   "GPT2": "mingpt://gpt2",
                   "deberta": "huggingface://microsoft/deberta-v2-xxlarge",
                   "LLAMA32": "huggingface://meta-llama/Llama-3.2-3B",
                   "Llama3B": "huggingface://meta-llama/Llama-3.2-3B",
                   "Llama3Bi": "huggingface://meta-llama/Llama-3.2-3B-Instruct",
                   "Llama1B": "huggingface://meta-llama/Llama-3.2-1B",
                   "Llama1Bi": "huggingface://meta-llama/Llama-3.2-1B-Instruct",
                   "Llama8B": "huggingface://meta-llama/Llama-3.1-8B",
                   "Llama8Bi": "huggingface://meta-llama/Llama-3.1-8B-Instruct",
                   "mdrnBertBase" : "huggingface://answerdotai/ModernBERT-base",
                   "mdrnBertLarge" : "huggingface://answerdotai/ModernBERT-large",
                   "spring" : "huggingface://facebook/bart-large"}
    assert transfo in implemented
    label_QK = "QK" if QscalK else "att"
    rep_ds_grph = "./ds_graph_%s_%s_"%(transfo, label_QK)
    rep_ds_edge = "./ds_edges_%s_%s_"%(transfo, label_QK)
    alig_file   = "./alig_AMR_%s"%(transfo)
    id_model = implemented[transfo]

    return alig_file, rep_ds_grph, rep_ds_edge, id_model