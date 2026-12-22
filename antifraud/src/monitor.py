class Rollback:
    def __init__(self,stable,candidate):
        self.stable=stable; self.active=candidate; self.bad=0
    def observe(self,n,errors,p95):
        if n<1000: return False
        self.bad=self.bad+1 if errors/n>.01 or p95>100 else 0
        if self.bad>=2:
            self.active=self.stable; return True
        return False
