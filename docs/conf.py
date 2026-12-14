project = "dmrs"
extensions = ["myst_parser"]
myst_enable_extensions = ["attrs_inline"]  # image widths: ![alt](path){width=170px}
myst_heading_anchors = 3  # lets pages link to another page's headings, as page.md#heading-slug
master_doc = "index"
html_theme = "alabaster"
html_theme_options = {
    # Alabaster's sidebar reads these; keep every section expanded, not just the current one.
    "sidebar_collapse": False,
    "sidebar_includehidden": True,
}
html_sidebars = {
    "**": ["about.html", "navigation.html", "relations.html", "searchbox.html"],
}
exclude_patterns = ["_build"]
