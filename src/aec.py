"""
Acoustic echo cancellation for the live voice session (src/live.py): libspeexdsp through ctypes, nothing to build.

The speaker and the microphone sit on one board, so without it the voice model hears its own answer and interrupts
itself. Both run on one codec clock (WM8960), which is what an echo canceller wants: no drift between what is played
and what is heard.

    aec = EchoCanceller(frame=320, tail=4096, rate=16000)
    clean = aec.process(mic_frame, played_frame)   # int16 arrays of `frame` samples; returns int16

`played_frame` is what went to the speaker at about the time `mic_frame` was heard: the caller delays it by the
playback latency (live.py measures it), and the filter's tail covers the rest and the room.

The preprocessor behind the canceller suppresses the echo the filter left and some steady noise.
"""
import ctypes
import ctypes.util

import numpy as np

SPEEX_ECHO_SET_SAMPLING_RATE = 24
SPEEX_PREPROCESS_SET_DENOISE = 0
SPEEX_PREPROCESS_SET_AGC = 2
SPEEX_PREPROCESS_SET_ECHO_SUPPRESS = 20
SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE = 22
SPEEX_PREPROCESS_SET_ECHO_STATE = 24


def _lib():
    name = ctypes.util.find_library("speexdsp") or "libspeexdsp.so.1"
    lib = ctypes.CDLL(name)
    lib.speex_echo_state_init.restype = ctypes.c_void_p
    lib.speex_echo_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.speex_echo_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.speex_echo_cancellation.argtypes = [ctypes.c_void_p] * 4
    lib.speex_echo_state_reset.argtypes = [ctypes.c_void_p]
    lib.speex_echo_state_destroy.argtypes = [ctypes.c_void_p]
    lib.speex_preprocess_state_init.restype = ctypes.c_void_p
    lib.speex_preprocess_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.speex_preprocess_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.speex_preprocess_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.speex_preprocess_state_destroy.argtypes = [ctypes.c_void_p]
    return lib


class EchoCanceller:
    def __init__(self, frame=320, tail=4096, rate=16000, suppress_db=-40, suppress_active_db=-15, denoise=True):
        self.frame = frame
        self.lib = _lib()
        self.echo = self.lib.speex_echo_state_init(frame, tail)
        rate_c = ctypes.c_int(rate)
        self.lib.speex_echo_ctl(self.echo, SPEEX_ECHO_SET_SAMPLING_RATE, ctypes.byref(rate_c))
        self.pre = self.lib.speex_preprocess_state_init(frame, rate)
        for what, value in ((SPEEX_PREPROCESS_SET_DENOISE, int(denoise)), (SPEEX_PREPROCESS_SET_AGC, 0),
                            (SPEEX_PREPROCESS_SET_ECHO_SUPPRESS, suppress_db),
                            (SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE, suppress_active_db)):
            v = ctypes.c_int(value)
            self.lib.speex_preprocess_ctl(self.pre, what, ctypes.byref(v))
        # the preprocessor takes the echo state itself, not a pointer to it
        self.lib.speex_preprocess_ctl(self.pre, SPEEX_PREPROCESS_SET_ECHO_STATE, ctypes.c_void_p(self.echo))
        self.out = np.zeros(frame, dtype=np.int16)

    def process(self, mic, played):
        """mic, played: int16 arrays of `frame` samples. Returns a new int16 array: the microphone without the echo."""
        mic = np.ascontiguousarray(mic, dtype=np.int16)
        played = np.ascontiguousarray(played, dtype=np.int16)
        self.lib.speex_echo_cancellation(self.echo, mic.ctypes.data, played.ctypes.data, self.out.ctypes.data)
        self.lib.speex_preprocess_run(self.pre, self.out.ctypes.data)
        return self.out.copy()

    def reset(self):
        self.lib.speex_echo_state_reset(self.echo)

    def close(self):
        if self.echo:
            self.lib.speex_preprocess_state_destroy(self.pre)
            self.lib.speex_echo_state_destroy(self.echo)
            self.echo = self.pre = None
