# Connection pools

Opening a database session on every request repeats the handshake and authentication. A pool keeps a fixed number of sessions open and lends them out. Callers wait when the pool is exhausted. A session should be returned in a clean state so the next borrower does not inherit an open transaction.
