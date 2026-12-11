from abc import ABC, abstractmethod

from aiogram import Router


class HandlerGroup(ABC):
    """A feature's handlers, registered on their own router."""

    def __init__(self):
        self.router = Router(name=type(self).__name__)
        self.register(self.router)

    @abstractmethod
    def register(self, router: Router) -> None: ...
