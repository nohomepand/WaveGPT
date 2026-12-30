import pathlib


_path_mkdir = pathlib.Path.mkdir
def mkdir(self: pathlib.Path, mode=0o777, parents=True, exist_ok=True):
    _path_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
    return self

def mkpardir(self: pathlib.Path, mode=0o777, parents=True, exist_ok=True):
    self.parent.mkdir(mode=mode, parents=parents, exist_ok=exist_ok)
    return self

pathlib.Path.mkdir = mkdir # type: ignore
pathlib.Path.mkpardir = mkpardir # type: ignore
