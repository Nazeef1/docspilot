"""Documentation sources to index (``sources.yaml``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class SourceConfig(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    type: Literal["web", "local"] = "web"
    # web sources
    start_urls: list[str] = Field(default_factory=list)
    sitemap: str | None = (
        None  # sitemap URL; when set, pages are discovered from it instead of by link-following
    )
    include_prefixes: list[str] = Field(default_factory=list)  # defaults to the start URLs
    exclude_patterns: list[str] = Field(default_factory=list)  # regexes matched against the full URL
    content_selector: str | None = None  # CSS selector of the main content element
    remove_selectors: list[str] = Field(default_factory=list)  # boilerplate to drop (banners, widgets)
    max_pages: int = 500
    # local sources (markdown/html files on disk)
    path: str | None = None
    base_url: str | None = None  # URL prefix used for citations of local files
    enabled: bool = True

    @model_validator(mode="after")
    def _check(self) -> SourceConfig:
        if self.type == "web" and not (self.start_urls or self.sitemap):
            raise ValueError(f"source {self.name}: web sources need start_urls or sitemap")
        if self.type == "local" and not self.path:
            raise ValueError(f"source {self.name}: local sources need a path")
        if self.type == "web" and not self.include_prefixes:
            self.include_prefixes = list(self.start_urls) or [self.sitemap.rsplit("/", 1)[0] + "/"]
        return self

    def allows(self, url: str) -> bool:
        if not any(url.startswith(p) for p in self.include_prefixes):
            return False
        return not any(re.search(p, url) for p in self.exclude_patterns)


def load_sources(
    path: str | Path, only: list[str] | None = None, include_disabled: bool = False
) -> list[SourceConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sources = [SourceConfig.model_validate(s) for s in raw.get("sources", [])]
    if only:
        missing = set(only) - {s.name for s in sources}
        if missing:
            raise ValueError(f"unknown sources: {sorted(missing)}")
        return [s for s in sources if s.name in only]
    return [s for s in sources if s.enabled or include_disabled]
