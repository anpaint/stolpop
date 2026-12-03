from optvl import OVLSolver


def dict_from_avl(file_name):
    
    ovl = OVLSolver(geo_file=file_name)
    dict = ovl.get_input_dict()

    return dict