"""EXW edge: offline detection and flagging of enset Xanthomonas wilt in wide-view farm images."""

import os
import tempfile

if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.join(tempfile.gettempdir(), "keras")
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mpl")
if "TF_CPP_MIN_LOG_LEVEL" not in os.environ:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

__version__ = "0.1.0"
