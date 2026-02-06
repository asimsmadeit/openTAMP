import multiprocessing as mp
from multiprocessing.managers import SyncManager
import gc

class _OTManager(SyncManager):
    pass

# Expose a GC trigger callable via the manager
_OTManager.register('gc_collect', callable=gc.collect)

class PicklableManagerRef:
    def __init__(self, address, authkey):
        self.address = address
        self.authkey = authkey
        self._mgr = None  # lazy, not pickled
    def _ensure(self):
        if self._mgr is None:
            # Register the callable name in the connecting client
            class _ClientManager(SyncManager):
                pass
            _ClientManager.register('gc_collect')
            m = _ClientManager(address=self.address, authkey=self.authkey)
            m.connect()
            self._mgr = m
        return self._mgr
    def gc_collect(self):
        try:
            m = self._ensure()
            m.gc_collect()
        except Exception:
            pass
    def __getstate__(self):
        return {'address': self.address, 'authkey': self.authkey}
    def __setstate__(self, state):
        self.address = state['address']
        self.authkey = state['authkey']
        self._mgr = None
