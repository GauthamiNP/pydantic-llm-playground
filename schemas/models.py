"""Schemas for the examples, adapted from the Pydantic article's case studies."""
from __future__ import annotations

import datetime

from pydantic import BaseModel, Field, field_validator, model_validator


class PythonPackage(BaseModel):
    name: str = Field(description="Package name as on PyPI, lowercase")
    author: str = Field(description="Original/first author")

    @field_validator("name")
    @classmethod
    def lowercase(cls, v: str) -> str:
        if v != v.lower():
            raise ValueError("package name must be lowercase")
        return v


class Packages(BaseModel):
    packages: list[PythonPackage] = Field(min_length=1)


class DateRange(BaseModel):
    start: datetime.date
    end: datetime.date

    @model_validator(mode="after")
    def ordered(self) -> "DateRange":
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


class SearchQuery(BaseModel):
    rewritten_query: str = Field(min_length=3)
    published_daterange: DateRange
    domains_allow_list: list[str]


# ---- tool schemas ---------------------------------------------------------
class LookupArgs(BaseModel):
    """Arguments the model must supply to lookup_package."""
    name: str = Field(description="PyPI package name")


class PackageInfo(BaseModel):
    """What we accept back from the (pretend) package registry."""
    name: str
    author: str = Field(min_length=1)
    first_release: datetime.date


# ---- information extraction -------------------------------------------
class PersonProfile(BaseModel):
    """Facts about one person, pulled out of free text."""
    name: str = Field(min_length=1, description="The person's name as written in the text")
    job_role: str = Field(default="", title="Job role", description="Their job title, in Title Case")
    experience_years: int | None = Field(
        default=None, ge=0, le=80, title="Experience",
        description="Years of work experience as a whole number, or null if not stated",
    )
    skills: list[str] = Field(default_factory=list, description="Skills, tools or languages mentioned")

    @field_validator("name", "job_role")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()
