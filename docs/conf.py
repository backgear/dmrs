project = "dmrs"
extensions = ["myst_parser"]
myst_heading_anchors = 3  # lets pages link to another page's headings, as page.md#heading-slug
master_doc = "index"
html_theme = "alabaster"
html_theme_options = {
    "globaltoc_collapse": False,
    "globaltoc_maxdepth": 2,
    "globaltoc_includehidden": True,
}
html_sidebars = {
    "**": ["about.html", "navigation.html", "relations.html", "searchbox.html"],
}
exclude_patterns = ["_build"]
