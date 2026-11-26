"""Registry shim: `fake_reorder` lives in fake.py; importing this module registers it."""

import s2st.backends.fake  # noqa: F401
