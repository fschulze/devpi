from enum import StrEnum
from pyramid.authorization import Authenticated
from pyramid.authorization import Everyone


class SpecialPrincipals(StrEnum):
    Authenticated = Authenticated
    Everyone = Everyone
    User = ":USER:"
