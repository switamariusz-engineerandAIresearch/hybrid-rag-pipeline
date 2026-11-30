# Leases and fencing

A lease grants one worker the right to act until a deadline. If that worker pauses and a replacement is appointed, the old worker may still attempt a write after it resumes. A fencing token travels with the lease. The storage system remembers the highest token it has accepted and rejects writes that present an older one.
