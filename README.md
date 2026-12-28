# Neuralese 1.1

An experimental way to keep a numeric state (a vector) in sync between a sender and a receiver over an unreliable network.

Instead of sending the full state every time, both sides predict the next state and the sender transmits only the largest corrections. If something goes wrong, the full state is sent again.

This is a **simulation for research**, not a network library: packets, delay and loss are simulated in memory.

## How it works

- **Sparse deltas:** only the `k_val` largest differences from the prediction are sent, rounded to 8 bits.
- **ACK/NACK:** the receiver checks version and checksum, then accepts or rejects each update with a reason.
- **Retries:** lost packets are resent up to `max_retries` times.
- **Checkpoints:** a full state is sent when the error is too large, or when recovery is needed.
- **Repeatable network:** delay, jitter and loss depend only on the seed, so runs can be compared.
- **Measurements:** bytes sent, latency, retransmissions and time out of sync.

## Run it

Needs Python 3.10 or newer and NumPy.

```bash
pip install numpy
python neura1.1.py
```

This runs the built-in tests. **Known issue:** 2 of the 13 tests fail (checked with Python 3.12 and NumPy 2.5):

- `test_lost_ack_and_duplicate_delivery_cached_ack`
- `test_retry_exhaustion_abandons_cleanly`

## Use it in code

The file name contains a dot, so copy it to `neura.py` before importing it.

```python
import numpy as np
from neura import ReliableNeuraleseV11, TransportConfig

start = np.zeros(64)
target = np.linspace(0.0, 0.01, 64)

link = ReliableNeuraleseV11(start, TransportConfig(), seed=1)
link.submit_update(0.0, target, 0.0, mode="SparseDelta", k_val=16)
link.advance_until(500.0)

print(link.is_synced(), link.total_wire_bytes)
```

## License

[MIT](LICENSE)
