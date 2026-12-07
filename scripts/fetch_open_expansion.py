from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fetch_open_corpus import (  # noqa: E402, F401
    DualRouteVerifiedDownloader,
    MANIFEST_A_PRIMARY_SPECS,
    download_verified_asset,
    main,
    run_fetch_all,
)

if __name__ == "__main__":
    raise SystemExit(main())
