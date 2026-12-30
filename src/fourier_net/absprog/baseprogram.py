import pathlib
import typing
import dataclasses
from abc import ABC, abstractmethod

@typing.dataclass_transform()
class _Config():
    base_dir: pathlib.Path
    pass

class Propmt():
    __suffix: str
    def __init__(self, suffix: str = "> ") -> None:
        self.__suffix = suffix

    def read_line(self, prefix: typing.Any) -> str:
        return input(f"{prefix}{self.__suffix}")

    def read_with_validation[T](
            self,
            prefix: typing.Any,
            cast_type: typing.Callable[[typing.Any], T] = str,
            value_range: typing.Callable[[T], T] = (lambda val: val),
            error_message: str = "[{value}]は有効な値ではありません({ex})",
        ) -> T:
        while True:
            try:
                value = self.read_line(prefix)
                cast_value = cast_type(value)
                return value_range(cast_value)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                print(error_message.format(**locals()))

    def read_int(self, prefix: str = "整数値を入力") -> int:
        return self.read_with_validation(prefix, cast_type=int)
    
    def read_float(self, prefix: str = "数値を入力") -> float:
        return self.read_with_validation(prefix, cast_type=float)

    def read_choice[T](self, prefix: str = "選択肢を入力", choices: dict[T, typing.Any] = {}) -> typing.Tuple[T, dict[T, typing.Any]]:
        def _contains(key: T) -> T:
            if key in choices:
                return key
            raise KeyError(key)
        tmp = ""
        for k, v in choices.items():
            tmp += f"{k} = {v}\n"
        prefix = f"{tmp}{prefix}"
        return self.read_with_validation(prefix, (lambda _: _), _contains), choices

    def read_posint(self, prefix: str = "正の整数値を入力") -> int:
        def _positive(v: int) -> int:
            if 0 < v < float("inf"):
                return v
            raise ArithmeticError(f"{v} <= 0")
        return self.read_with_validation(prefix, cast_type=int, value_range=_positive)

    def read_posfloat(self, prefix: str = "正の数値を入力") -> float:
        def _positive(v: float) -> float:
            if 0 < v < float("inf"):
                return v
            raise ArithmeticError(f"{v} <= 0")
        return self.read_with_validation(prefix, cast_type=float, value_range=_positive)
        

class _Program(ABC):
    __config: _Config
    def __init__(self, config: _Config):
        self.__config = config

    @property
    def config(self):
        return self.__config

    @abstractmethod
    def doit(self): ...

if __name__ == "__main__":
    p = Propmt()
    s = p.read_line("行")
    print(s)
    k, d = p.read_choice(choices=dict(a=10,b=20))
    print(k, d, d[k])