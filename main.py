from dependencies import transfo_to_filenames
from alig.alig_file_maker import make_aligs


def make_alig_file(transfo):
    alig_file, _, _, model_id = transfo_to_filenames(transfo, True)
    make_aligs(fichier_out=alig_file, split=True, court=False, nom_modele=model_id)



if __name__ == "__main__":
    make_alig_file("robertaBase")