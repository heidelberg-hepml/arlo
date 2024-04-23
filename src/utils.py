import transforms 

def get_transformations(transforms_list):
    func = []
    for name, kwargs in transforms_list.items():
        func.append(getattr(transforms, name)(**kwargs))
    return func
