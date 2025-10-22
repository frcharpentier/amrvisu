# AMR visualisation tool

## Prerequisites

Install the following packages with `pip`:

`transformers`, `fire`, `penman` and `lxml`. (The transformer library is only needed for the tokenizers. No need to install `torch`.) 

also install `graphviz` and `pygraphviz` (Preferably with conda, if under windows.)

You will also need a modified version of the `amr-utils ` library by A-Blodgett : Run the following :

`git clone https://github.com/ablodge/amr-utils.git`

make sure the checked-out commit has number `be5534db1312dc7c6ba25ee50eafeb0d0f5e3f69`

apply the patch with the command :

`git apply ./diff_be5534d_1ef1da1.diff`

Install the library :

`pip install ./amr-utils`



## Copyrighted material

 You will need a copy of the LDC_2020_T02 dataset under a location specified in the file `dependencies.py`. (change the values of the variables `AMR_REP_TRAINING`, `AMR_REP_DEV`, `AMR_REP_TEST`, `SNT_REP_TRAINING`, `SNT_REP_DEV` and `SNT_REP_TEST`.)

You will also need a copy of the `pb2va.tsv` file of VerbAtlas You can download it from https://verbatlas.org/downloads/VerbAtlas-1.1.0.zip, change the location of the file in the variable `PROPBANK_TO_VERBATLAS` in the file `dependencies.py`.

The function also assumes you have the leamr alignments by Blodgett et al. Get them from https://github.com/ablodge/leamr/tree/master/data-release/alignments., and input the locations in the variable `PREFIXE_ALIGNEMENTS` of the file `dependencies.py`.

## Instructions

To build an visualisation file, an example is provided in `main.py`. Just run it. The main function is `make_aligs`.

To visualize this file, follow the example in `visualisation.py`, and open a web browser at http://localhost:8081
