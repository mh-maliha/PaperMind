"""A minimal stand-in for `streamlit` used to smoke-test page scripts when
Streamlit itself is not installed (e.g. in CI containers). It executes every
code path that doesn't depend on a user click and records what was rendered.

When Streamlit *is* installed, tests use `streamlit.testing.v1.AppTest` instead.
"""
from __future__ import annotations

import types


class StopPage(Exception):
    pass


class RerunPage(Exception):
    pass


class Dummy:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return Dummy()

    def __getattr__(self, name):
        return Dummy()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __bool__(self):
        return False

    def __iter__(self):
        return iter([])


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


class _Cache:
    def __call__(self, *dargs, **dkw):
        if dargs and callable(dargs[0]):
            return dargs[0]
        return lambda f: f

    def clear(self):
        pass


def make_stub(chat_question: str | None = None, button_labels_true: set[str] | None = None):
    st = types.ModuleType("streamlit")
    st.session_state = SessionState()
    st.rendered = []
    st.errors = []
    button_labels_true = button_labels_true or set()

    def rec(kind):
        def f(*a, **k):
            st.rendered.append((kind, a[:1]))
            return Dummy()
        return f

    for name in ["title", "header", "subheader", "markdown", "write", "caption", "info", "success", "warning",
                 "code", "divider", "json", "text", "latex", "image", "set_page_config", "page_link", "toast",
                 "bar_chart", "scatter_chart", "line_chart", "plotly_chart", "balloons", "html", "badge",
                 "link_button", "logo"]:
        setattr(st, name, rec(name))

    def error(*a, **k):
        st.errors.append(a[0] if a else "")
        st.rendered.append(("error", a[:1]))
    st.error = error

    def dataframe(data=None, *a, **k):
        import pandas as pd
        if data is not None and not isinstance(data, pd.DataFrame):
            pd.DataFrame(data)
        st.rendered.append(("dataframe", (getattr(data, "shape", None),)))
    st.dataframe = dataframe
    st.table = dataframe

    def metric(label, value, *a, **k):
        st.rendered.append(("metric", (label, value)))
    st.metric = metric

    class Col(types.SimpleNamespace):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def columns(spec, *a, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Col(**{n_: getattr(st, n_) for n_ in dir(st) if not n_.startswith("_")}) for _ in range(n)]
    st.columns = columns

    def tabs(labels):
        return [Dummy() for _ in labels]
    st.tabs = tabs

    def ctx(*a, **k):
        return Dummy()
    for name in ["expander", "container", "form", "status", "chat_message", "sidebar", "empty", "popover", "spinner"]:
        setattr(st, name, ctx)

    st.progress = lambda *a, **k: Dummy()
    st.cache_resource = _Cache()
    st.cache_data = _Cache()

    def button(label, *a, **k):
        return label in button_labels_true
    st.button = button
    st.form_submit_button = lambda label, *a, **k: label in button_labels_true

    def download_button(label, data, *a, **k):
        assert data is not None and len(data) > 0, f"empty download for {label}"
        st.rendered.append(("download", (label, len(data))))
        return False
    st.download_button = download_button

    def selectbox(label, options, index=0, *a, **k):
        options = list(options)
        return options[index] if options else None
    st.selectbox = selectbox

    def choice(label, options, *a, default=None, selection_mode="single", **k):
        options = list(options)
        if default is not None:
            return default
        return [] if selection_mode == "multi" else (options[0] if options else None)
    st.pills = choice
    st.segmented_control = choice

    def multiselect(label, options, default=None, key=None, *a, **k):
        options = list(options)
        if key and key in st.session_state and st.session_state[key]:
            return st.session_state[key]
        return default if default else options      # select all by default to exercise pages
    st.multiselect = multiselect

    st.radio = lambda label, options, index=0, *a, **k: list(options)[index or 0]
    st.text_input = lambda label, value="", *a, **k: value or ""
    st.text_area = lambda label, value="", *a, **k: value or ""
    st.number_input = lambda label, min_value=None, max_value=None, value=None, *a, **k: value if value is not None else min_value
    st.slider = lambda label, min_value=None, max_value=None, value=None, *a, **k: value
    st.toggle = lambda label, value=False, *a, **k: value
    st.checkbox = lambda label, value=False, *a, **k: value
    st.file_uploader = lambda *a, **k: None
    st.chat_input = lambda *a, **k: chat_question

    def stop():
        raise StopPage()
    st.stop = stop

    def rerun():
        raise RerunPage()
    st.rerun = rerun
    st.switch_page = lambda *a, **k: None
    return st
