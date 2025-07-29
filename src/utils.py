import transforms


def get_transformations(transforms_list, doc=None):
    func = []
    for name, kwargs in transforms_list.items():
        if name == "StandardizeFromFile" and doc is not None:
            kwargs["model_dir"] = doc.basedir
        func.append(getattr(transforms, name)(**kwargs))
    return func
