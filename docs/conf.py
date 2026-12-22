"""Sphinx configuration for dwigradunwarp documentation."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as get_version

# -- Project information -----------------------------------------------------

project = "dwigradunwarp"
author = "Daniel Uher (based on the Human Connectome Project)"
copyright = "2026, Daniel Uher (based on the Human Connectome Project)"

try:
    release = get_version("dwigradunwarp")
except PackageNotFoundError:
    release = "0.0.0+unknown"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxarg.ext",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- MyST-Parser configuration -----------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
]
myst_heading_anchors = 3

# -- Autodoc & Napoleon configuration ----------------------------------------

autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autosummary_generate = True

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True

# -- Intersphinx configuration -----------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "nibabel": ("https://nipy.org/nibabel/", None),
}

# -- Copybutton configuration ------------------------------------------------

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- HTML output options -----------------------------------------------------

html_theme = "furo"
html_title = f"{project} {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "source_repository": "https://github.com/daniuher/dwigradunwarp",
    "source_branch": "main",
    "source_directory": "docs/",
}

# -- Google Search Console verification --------------------------------------

GOOGLE_SITE_VERIFICATION = "MuEzHx0icT6CZwxXxOTR8xcMbvdqukvcryNAn6zpyIw"

def add_google_verification_meta(app, pagename, templatename, context, doctree):
    if pagename == app.config.master_doc and GOOGLE_SITE_VERIFICATION:
        tag = (
            '<meta name="google-site-verification" '
            f'content="{GOOGLE_SITE_VERIFICATION}" />'
        )
        existing = context.get("metatags", "")
        context["metatags"] = f"{existing}\n{tag}" if existing else tag

def setup(app):
    app.connect("html-page-context", add_google_verification_meta)
