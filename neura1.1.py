from dataclasses import dataclass
import hashlib
import heapq
from math import ceil, log2
import unittest
import numpy as np


def state_digest(vec: np.ndarray) -> str:
  q = np.round(vec * 1e5).astype(np.float32).tobytes()
  return hashlib.blake2b(q, digest_size=16).hexdigest()


@dataclass
class TransportConfig:
  bandwidth_mbps: float = 10.0
  one_way_ms: float = 25.0
  jitter_ms: float = 8.0
  data_loss: float = 0.02
  ack_loss: float = 0.01
  nack_loss: float = 0.01
  rto_ms: float = 250.0
  max_retries: int = 8
  base_compute_ms: float = 5.0
  rx_proc_ms: float = 1.0
  delta_header_bytes: int = 18
  ckpt_header_bytes: int = 24
  ack_bytes: int = 48
  nack_bytes: int = 40
  b_state: int = 32
  b_delta: int = 8
  hint_gain: float = 0.5
  predictor_version: int = 1
  drift_threshold: float = 0.015
  lam: float = 100.0
  switch_cost_ms: float = 2.0
  enable_error_feedback: bool = False


@dataclass
class CachedResponse:
  kind: str
  seq: int
  epoch: int
  recovery_epoch: int
  checkpoint_seq: int
  base_ver: int
  base_digest: str
  applied_ver: int
  resulting_state: np.ndarray | None
  resulting_digest: str
  reason: str = ""
  receiver_epoch: int = -1
  receiver_recovery_epoch: int = -1


@dataclass
class OutgoingPacket:
  seq: int
  kind: str
  epoch: int
  recovery_epoch: int
  checkpoint_seq: int
  predictor_version: int
  base_ver: int
  base_digest: str
  resulting_state: np.ndarray
  resulting_digest: str
  delta_vec: np.ndarray | None
  pending_residual: np.ndarray
  wire_bytes: int
  created_ms: float
  state_origin_ms: float
  attempt: int = 0
  first_tx_ms: float = -1.0
  acked: bool = False
  abandoned: bool = False


class MatchedTraceChannel:
  """Deterministic per-(seed, seq, attempt, direction) network event generator."""

  def __init__(self, cfg: TransportConfig, seed: int = 42):
    self.cfg = cfg
    self.seed = seed
    self.bytes_per_ms = (cfg.bandwidth_mbps * 1e6 / 8.0) / 1000.0

  def _rng(self, seq: int, attempt: int, channel_tag: str) -> np.random.Generator:
    msg = f"{self.seed}:{seq}:{attempt}:{channel_tag}".encode("utf-8")
    digest = hashlib.blake2b(msg, digest_size=8).digest()
    subseed = int.from_bytes(digest, "little")
    return np.random.default_rng(subseed)

  def sample_fwd(self, seq: int, attempt: int) -> tuple[float, bool]:
    rng = self._rng(seq, attempt, "fwd")
    owd = max(1.0, self.cfg.one_way_ms +
              rng.uniform(-self.cfg.jitter_ms, self.cfg.jitter_ms))
    lost = bool(rng.random() < self.cfg.data_loss)
    return owd, lost

  def sample_rev(self, seq: int, attempt: int, is_nack: bool) -> tuple[float, bool]:
    rng = self._rng(seq, attempt, "nack" if is_nack else "ack")
    owd = max(1.0, self.cfg.one_way_ms +
              rng.uniform(-self.cfg.jitter_ms, self.cfg.jitter_ms))
    rate = self.cfg.nack_loss if is_nack else self.cfg.ack_loss
    lost = bool(rng.random() < rate)
    return owd, lost


class ReliableNeuraleseV11:
  """Single-dependent-delta transport core with ACK integrity, explicit NACKs,
  checkpoint fencing, and wire/latency/distortion accounting.
  """

  def __init__(self, init_state: np.ndarray, cfg: TransportConfig, seed: int = 42):
    if cfg.enable_error_feedback:
      raise NotImplementedError(
          "Error feedback is experimental and disabled in the v1.1 core."
      )

    self.cfg = cfg
    self.N = int(init_state.shape[0])
    self.link = MatchedTraceChannel(cfg, seed=seed)
    self.heap: list[tuple[float, int, str, dict]] = []
    self._ev_counter = 0

    self.tx_prev_anchor = init_state.copy()
    self.tx_anchor = init_state.copy()
    self.tx_ver = 0
    self.tx_epoch = 0
    self.tx_recovery_epoch = 0
    self.committed_feedback = np.zeros(self.N, dtype=np.float64)

    self.rx_prev_anchor = init_state.copy()
    self.rx_anchor = init_state.copy()
    self.rx_ver = 0
    self.rx_epoch = 0
    self.rx_recovery_epoch = 0
    self.rx_last_state = init_state.copy()
    self.rx_last_time_ms = 0.0

    self.processed_seqs: dict[int, CachedResponse] = {}
    self.active_pkt: OutgoingPacket | None = None
    self.next_seq = 1
    self.next_recovery_epoch = 1
    self.tx_link_free_ms = 0.0
    self.rx_link_free_ms = 0.0

    self.unsync_since_ms: float | None = None
    self.unsync_time_ms = 0.0
    self.last_clock_ms = 0.0
    self.recovery_completion_ms_list: list[float] = []
    self.nack_reasons: list[str] = []
    self.duplicate_acks_resent = 0

    self.recovery_required = False
    self.recovery_reason: str | None = None
    self.peer_epoch_floor = 0
    self.peer_recovery_epoch_floor = 0

    self.forward_bytes = 0
    self.reverse_bytes = 0
    self.data_attempts = 0
    self.ack_attempts = 0
    self.nack_attempts = 0
    self.retransmissions = 0
    self.queue_wait_ms_list: list[float] = []
    self.ser_lat_ms_list: list[float] = []
    self.ack_ser_ms_list: list[float] = []
    self.deliv_lat_ms_list: list[float] = []
    self.sync_lat_ms_list: list[float] = []
    self.update_age_at_apply_ms_list: list[float] = []
    self.time_integrated_distortion = 0.0

  @property
  def total_wire_bytes(self) -> int:
    return self.forward_bytes + self.reverse_bytes

  def is_synced(self) -> bool:
    # After an abandoned or rejected update both sides can still hold the same
    # old state, but the receiver is missing an update until recovery is done.
    return (
        not self.recovery_required
        and self.tx_ver == self.rx_ver
        and self.tx_epoch == self.rx_epoch
        and self.tx_recovery_epoch == self.rx_recovery_epoch
        and state_digest(self.tx_anchor) == state_digest(self.rx_anchor)
        and state_digest(self.tx_prev_anchor) == state_digest(self.rx_prev_anchor)
    )

  def _integrate_distortion_to(self, target_ms: float) -> None:
    if target_ms <= self.last_clock_ms:
      return
    dt_sec = (target_ms - self.last_clock_ms) / 1000.0
    rmse = float(np.sqrt(np.mean((self.rx_last_state - self.rx_anchor) ** 2)))
    self.time_integrated_distortion += rmse * dt_sec

    if not self.is_synced():
      if self.unsync_since_ms is None:
        self.unsync_since_ms = self.last_clock_ms
      self.unsync_time_ms += target_ms - self.last_clock_ms
    elif self.unsync_since_ms is not None:
      self.recovery_completion_ms_list.append(target_ms - self.unsync_since_ms)
      self.unsync_since_ms = None

    self.last_clock_ms = target_ms

  def _push(self, t_ms: float, ev_type: str, payload: dict) -> None:
    self._ev_counter += 1
    heapq.heappush(self.heap, (t_ms, self._ev_counter, ev_type, payload))

  def _delta_wire_bytes(self, k_val: int) -> int:
    idx_bits = ceil(log2(max(2, self.N)))
    payload_bits = k_val * (idx_bits + self.cfg.b_delta)
    return ceil(payload_bits / 8) + self.cfg.delta_header_bytes

  def _full_wire_bytes(self) -> int:
    return ceil(self.N * self.cfg.b_state / 8) + self.cfg.ckpt_header_bytes

  def _transmit_attempt(self, pkt: OutgoingPacket, now_ms: float, is_retry: bool) -> None:
    queue_wait = max(0.0, now_ms - (pkt.created_ms + self.cfg.base_compute_ms))
    self.queue_wait_ms_list.append(queue_wait)
    pkt.attempt += 1
    if is_retry:
      self.retransmissions += 1
    if pkt.first_tx_ms < 0.0:
      pkt.first_tx_ms = now_ms

    ser_ms = pkt.wire_bytes / self.link.bytes_per_ms
    self.ser_lat_ms_list.append(ser_ms)
    self.forward_bytes += pkt.wire_bytes
    self.data_attempts += 1
    self.tx_link_free_ms = now_ms + ser_ms

    owd_fwd, data_lost = self.link.sample_fwd(pkt.seq, pkt.attempt)
    if not data_lost:
      self._push(now_ms + ser_ms + owd_fwd, "DATA_ARRIVAL",
                 {"seq": pkt.seq, "attempt": pkt.attempt, "pkt": pkt})
    self._push(now_ms + ser_ms + self.cfg.rto_ms, "TIMEOUT",
               {"seq": pkt.seq, "attempt": pkt.attempt})

  def _send_cached_response(self, resp: CachedResponse, rx_ready_ms: float,
                            attempt_tag: int) -> None:
    is_nack = resp.kind == "NACK"
    start_ms = max(rx_ready_ms, self.rx_link_free_ms)
    wire_sz = self.cfg.nack_bytes if is_nack else self.cfg.ack_bytes
    ser_ms = wire_sz / self.link.bytes_per_ms
    self.rx_link_free_ms = start_ms + ser_ms
    self.reverse_bytes += wire_sz
    self.ack_ser_ms_list.append(ser_ms)
    if is_nack:
      self.nack_attempts += 1
    else:
      self.ack_attempts += 1

    owd_rev, rev_lost = self.link.sample_rev(resp.seq, attempt_tag, is_nack=is_nack)
    if not rev_lost:
      self._push(
          start_ms + ser_ms + owd_rev,
          "NACK_ARRIVAL" if is_nack else "ACK_ARRIVAL",
          {
              "seq": resp.seq, "epoch": resp.epoch,
              "recovery_epoch": resp.recovery_epoch,
              "checkpoint_seq": resp.checkpoint_seq,
              "base_ver": resp.base_ver, "base_digest": resp.base_digest,
              "applied_ver": resp.applied_ver,
              "resulting_state": resp.resulting_state.copy()
                  if resp.resulting_state is not None else None,
              "resulting_digest": resp.resulting_digest,
              "reason": resp.reason,
              "receiver_epoch": resp.receiver_epoch,
              "receiver_recovery_epoch": resp.receiver_recovery_epoch,
          },
      )

  def submit_update(self, step_ms: float, target_state: np.ndarray,
                    state_origin_ms: float, mode: str, k_val: int = 204,
                    force_checkpoint: bool = False) -> bool:
    if self.recovery_reason == "UNSUPPORTED_PREDICTOR_VERSION":
      raise RuntimeError(
          "Cannot transmit until predictor-version negotiation succeeds."
      )

    self._integrate_distortion_to(step_ms)
    self.rx_last_state = target_state.copy()
    self.rx_last_time_ms = step_ms

    if self.active_pkt is not None and not self.active_pkt.acked and not self.active_pkt.abandoned:
      return False

    base_ver = self.tx_ver
    base_dig = state_digest(self.tx_anchor)
    pred = self.tx_anchor + self.cfg.hint_gain * (self.tx_anchor - self.tx_prev_anchor)
    residual_src = target_state - pred

    k_eff = min(max(1, k_val), self.N)
    idx = np.argpartition(np.abs(residual_src), -k_eff)[-k_eff:]
    sel = residual_src[idx]
    q_levels = 2 ** (self.cfg.b_delta - 1) - 1
    q_step = max(float(np.max(np.abs(sel))), 1e-12) / q_levels
    delta_vec = np.zeros(self.N, dtype=np.float64)
    delta_vec[idx] = np.round(sel / q_step) * q_step
    cand_rmse = float(np.sqrt(np.mean((target_state - (pred + delta_vec)) ** 2)))

    send_ckpt = (self.recovery_required or force_checkpoint or
                 mode == "FullSync" or cand_rmse > self.cfg.drift_threshold)
    seq = self.next_seq
    self.next_seq += 1
    created_ms = step_ms + self.cfg.base_compute_ms
    send_at_ms = max(created_ms, self.tx_link_free_ms)

    if send_ckpt:
      rec_epoch = max(self.next_recovery_epoch, self.peer_recovery_epoch_floor + 1)
      self.next_recovery_epoch = rec_epoch + 1
      checkpoint_epoch = max(self.tx_epoch, self.peer_epoch_floor) + 1
      res_state = target_state.copy()
      pkt = OutgoingPacket(
          seq=seq, kind="FullSync", epoch=checkpoint_epoch,
          recovery_epoch=rec_epoch, checkpoint_seq=seq,
          predictor_version=self.cfg.predictor_version,
          base_ver=base_ver, base_digest=base_dig,
          resulting_state=res_state, resulting_digest=state_digest(res_state),
          delta_vec=None, pending_residual=np.zeros(self.N),
          wire_bytes=self._full_wire_bytes(), created_ms=created_ms,
          state_origin_ms=state_origin_ms,
      )
    else:
      res_state = pred + delta_vec
      pkt = OutgoingPacket(
          seq=seq, kind="SparseDelta", epoch=self.tx_epoch,
          recovery_epoch=self.tx_recovery_epoch, checkpoint_seq=0,
          predictor_version=self.cfg.predictor_version,
          base_ver=base_ver, base_digest=base_dig,
          resulting_state=res_state, resulting_digest=state_digest(res_state),
          delta_vec=delta_vec, pending_residual=residual_src - delta_vec,
          wire_bytes=self._delta_wire_bytes(k_eff), created_ms=created_ms,
          state_origin_ms=state_origin_ms,
      )

    self.active_pkt = pkt
    self._transmit_attempt(pkt, send_at_ms, is_retry=False)
    return True

  def advance_until(self, until_ms: float) -> None:
    while self.heap and self.heap[0][0] <= until_ms:
      ev_time, _, ev_type, info = heapq.heappop(self.heap)
      self._integrate_distortion_to(ev_time)
      seq = info["seq"]

      if ev_type == "DATA_ARRIVAL":
        pkt: OutgoingPacket = info["pkt"]
        if pkt.abandoned:
          continue
        rx_done_ms = ev_time + self.cfg.rx_proc_ms

        if seq in self.processed_seqs:
          self.duplicate_acks_resent += 1
          self._send_cached_response(self.processed_seqs[seq], rx_done_ms, info["attempt"])
          continue

        if pkt.kind == "FullSync":
          if pkt.recovery_epoch <= self.rx_recovery_epoch or pkt.epoch <= self.rx_epoch:
            nack = CachedResponse(
                kind="NACK", seq=seq, epoch=pkt.epoch,
                recovery_epoch=pkt.recovery_epoch, checkpoint_seq=pkt.checkpoint_seq,
                base_ver=pkt.base_ver, base_digest=pkt.base_digest,
                applied_ver=self.rx_ver, resulting_state=None,
                resulting_digest=state_digest(self.rx_anchor),
                reason="EPOCH_MISMATCH", receiver_epoch=self.rx_epoch,
                receiver_recovery_epoch=self.rx_recovery_epoch,
            )
            self.nack_reasons.append(nack.reason)
            self._send_cached_response(nack, rx_done_ms, info["attempt"])
            continue

          self.rx_anchor = pkt.resulting_state.copy()
          self.rx_prev_anchor = pkt.resulting_state.copy()
          self.rx_ver = pkt.seq
          self.rx_epoch = pkt.epoch
          self.rx_recovery_epoch = pkt.recovery_epoch
          ack_rec = CachedResponse(
              kind="ACK", seq=seq, epoch=pkt.epoch,
              recovery_epoch=pkt.recovery_epoch, checkpoint_seq=pkt.checkpoint_seq,
              base_ver=pkt.base_ver, base_digest=pkt.base_digest,
              applied_ver=pkt.seq, resulting_state=self.rx_anchor.copy(),
              resulting_digest=state_digest(self.rx_anchor),
              receiver_epoch=self.rx_epoch,
              receiver_recovery_epoch=self.rx_recovery_epoch,
          )
          self.processed_seqs[seq] = ack_rec
          self.deliv_lat_ms_list.append(max(0.0, rx_done_ms - pkt.created_ms))
          self.update_age_at_apply_ms_list.append(max(0.0, rx_done_ms - pkt.state_origin_ms))
          self._send_cached_response(ack_rec, rx_done_ms, info["attempt"])

        else:
          cur_rx_digest = state_digest(self.rx_anchor)
          reject_reason = ""
          if pkt.predictor_version != self.cfg.predictor_version:
            reject_reason = "UNSUPPORTED_PREDICTOR_VERSION"
          elif pkt.epoch != self.rx_epoch or pkt.recovery_epoch != self.rx_recovery_epoch:
            reject_reason = "EPOCH_MISMATCH"
          elif pkt.base_ver != self.rx_ver:
            reject_reason = "BASE_VERSION_MISMATCH"
          elif pkt.base_digest != cur_rx_digest:
            reject_reason = "BASE_DIGEST_MISMATCH"
          elif pkt.delta_vec is None:
            reject_reason = "BASE_DIGEST_MISMATCH"

          if reject_reason:
            nack_rec = CachedResponse(
                kind="NACK", seq=seq, epoch=pkt.epoch,
                recovery_epoch=pkt.recovery_epoch, checkpoint_seq=pkt.checkpoint_seq,
                base_ver=pkt.base_ver, base_digest=pkt.base_digest,
                applied_ver=self.rx_ver, resulting_state=None,
                resulting_digest=cur_rx_digest, reason=reject_reason,
                receiver_epoch=self.rx_epoch,
                receiver_recovery_epoch=self.rx_recovery_epoch,
            )
            self.nack_reasons.append(reject_reason)
            self._send_cached_response(nack_rec, rx_done_ms, info["attempt"])
            continue

          rx_pred = self.rx_anchor + self.cfg.hint_gain * (self.rx_anchor - self.rx_prev_anchor)
          self.rx_prev_anchor = self.rx_anchor.copy()
          self.rx_anchor = rx_pred + pkt.delta_vec
          self.rx_ver = pkt.seq
          ack_rec = CachedResponse(
              kind="ACK", seq=seq, epoch=pkt.epoch,
              recovery_epoch=pkt.recovery_epoch, checkpoint_seq=pkt.checkpoint_seq,
              base_ver=pkt.base_ver, base_digest=pkt.base_digest,
              applied_ver=pkt.seq, resulting_state=self.rx_anchor.copy(),
              resulting_digest=state_digest(self.rx_anchor),
              receiver_epoch=self.rx_epoch,
              receiver_recovery_epoch=self.rx_recovery_epoch,
          )
          self.processed_seqs[seq] = ack_rec
          self.deliv_lat_ms_list.append(max(0.0, rx_done_ms - pkt.created_ms))
          self.update_age_at_apply_ms_list.append(max(0.0, rx_done_ms - pkt.state_origin_ms))
          self._send_cached_response(ack_rec, rx_done_ms, info["attempt"])

      elif ev_type == "ACK_ARRIVAL":
        pkt = self.active_pkt
        if pkt is None or pkt.seq != seq or pkt.acked or pkt.abandoned:
          continue

        if pkt.kind == "FullSync":
          valid_ack = (
              info["seq"] == pkt.seq and info["epoch"] == pkt.epoch
              and info["recovery_epoch"] == pkt.recovery_epoch
              and info["checkpoint_seq"] == pkt.checkpoint_seq
              and info["applied_ver"] == pkt.seq
              and info["resulting_digest"] == pkt.resulting_digest
              and info["resulting_state"] is not None
              and state_digest(info["resulting_state"]) == info["resulting_digest"]
          )
          if not valid_ack:
            continue
          pkt.acked = True
          self.active_pkt = None
          self.tx_anchor = info["resulting_state"].copy()
          self.tx_prev_anchor = info["resulting_state"].copy()
          self.tx_ver = info["applied_ver"]
          self.tx_epoch = info["epoch"]
          self.tx_recovery_epoch = info["recovery_epoch"]
          self.recovery_required = False
          self.recovery_reason = None
          self.peer_epoch_floor = max(self.peer_epoch_floor, self.tx_epoch)
          self.peer_recovery_epoch_floor = max(self.peer_recovery_epoch_floor, self.tx_recovery_epoch)
          self.next_recovery_epoch = max(self.next_recovery_epoch, self.tx_recovery_epoch + 1)
          self.sync_lat_ms_list.append(max(0.0, ev_time - pkt.created_ms))
        else:
          valid_ack = (
              info["seq"] == pkt.seq and info["epoch"] == pkt.epoch
              and info["recovery_epoch"] == pkt.recovery_epoch
              and info["checkpoint_seq"] == pkt.checkpoint_seq
              and info["base_ver"] == pkt.base_ver
              and info["base_digest"] == pkt.base_digest
              and info["applied_ver"] == pkt.seq
              and info["resulting_digest"] == pkt.resulting_digest
              and info["resulting_state"] is not None
              and state_digest(info["resulting_state"]) == info["resulting_digest"]
          )
          if not valid_ack:
            continue
          pkt.acked = True
          self.active_pkt = None
          self.tx_prev_anchor = self.tx_anchor.copy()
          self.tx_anchor = info["resulting_state"].copy()
          self.tx_ver = info["applied_ver"]
          self.sync_lat_ms_list.append(max(0.0, ev_time - pkt.created_ms))

      elif ev_type == "NACK_ARRIVAL":
        pkt = self.active_pkt
        if pkt is None or pkt.seq != seq or pkt.acked or pkt.abandoned:
          continue
        valid_identity = (
            info["seq"] == pkt.seq and info["epoch"] == pkt.epoch
            and info["recovery_epoch"] == pkt.recovery_epoch
            and info["checkpoint_seq"] == pkt.checkpoint_seq
            and info["base_ver"] == pkt.base_ver
            and info["base_digest"] == pkt.base_digest
        )
        if not valid_identity:
          continue

        if info["receiver_epoch"] >= 0:
          self.peer_epoch_floor = max(self.peer_epoch_floor, info["receiver_epoch"])
        if info["receiver_recovery_epoch"] >= 0:
          self.peer_recovery_epoch_floor = max(
              self.peer_recovery_epoch_floor, info["receiver_recovery_epoch"]
          )

        reason = info["reason"]
        pkt.abandoned = True
        self.active_pkt = None
        if reason in {"BASE_VERSION_MISMATCH", "BASE_DIGEST_MISMATCH", "EPOCH_MISMATCH"}:
          self.recovery_required = True
          self.recovery_reason = reason
        elif reason == "UNSUPPORTED_PREDICTOR_VERSION":
          self.recovery_required = True
          self.recovery_reason = reason
          raise RuntimeError(
              "Predictor version negotiation is required; FullSync alone cannot resolve this incompatibility."
          )
        else:
          self.recovery_required = True
          self.recovery_reason = f"UNKNOWN_NACK:{reason}"

      elif ev_type == "TIMEOUT":
        pkt = self.active_pkt
        if pkt is None or pkt.seq != seq or pkt.acked or pkt.abandoned:
          continue
        if info["attempt"] != pkt.attempt:
          continue
        if pkt.attempt <= self.cfg.max_retries:
          send_at = max(ev_time, self.tx_link_free_ms)
          self._transmit_attempt(pkt, send_at, is_retry=True)
        else:
          pkt.abandoned = True
          self.active_pkt = None
          self.recovery_required = True
          self.recovery_reason = "RETRY_EXHAUSTED"

    if until_ms > self.last_clock_ms:
      self._integrate_distortion_to(until_ms)


class TestReliableNeuraleseV11(unittest.TestCase):
  def setUp(self):
    self.N = 64
    self.s0 = np.zeros(self.N, dtype=np.float64)
    self.s1 = np.linspace(0.0, 0.01, self.N)

  def test_lost_ack_and_duplicate_delivery_cached_ack(self):
    # The timeout must exceed the longest round trip (about 67 ms). Otherwise the
    # packet is resent again before the reply to the first retry can arrive.
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, rto_ms=100.0, max_retries=3)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=1)
    orig_rev = t.link.sample_rev
    call_idx = {"n": 0}
    def drop_first_ack(seq, attempt, is_nack):
      call_idx["n"] += 1
      owd, _ = orig_rev(seq, attempt, is_nack)
      return owd, call_idx["n"] == 1
    t.link.sample_rev = drop_first_ack
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    t.advance_until(500.0)
    self.assertTrue(t.is_synced())
    self.assertEqual(t.rx_ver, 1)
    self.assertEqual(t.tx_ver, 1)
    self.assertEqual(t.retransmissions, 1)
    self.assertGreaterEqual(t.duplicate_acks_resent, 1)
    self.assertGreater(t.reverse_bytes, 0)

  def test_stale_base_emits_explicit_nack_and_recovers(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=2)
    t.rx_anchor = self.s1.copy()
    t.rx_ver = 99
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    t.advance_until(200.0)
    self.assertIn("BASE_VERSION_MISMATCH", t.nack_reasons)
    self.assertIsNone(t.active_pkt)
    self.assertEqual(t.retransmissions, 0)
    s2 = self.s1 + 0.02
    self.assertTrue(t.submit_update(210.0, s2, 210.0, mode="FullSync", force_checkpoint=True))
    t.advance_until(500.0)
    self.assertTrue(t.is_synced())
    self.assertEqual(t.tx_ver, t.rx_ver)

  def test_checkpoint_reordering_fenced(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=3)
    t.rx_recovery_epoch = 2
    t.rx_epoch = 2
    stale_ckpt = OutgoingPacket(
        seq=5, kind="FullSync", epoch=1, recovery_epoch=1, checkpoint_seq=5,
        predictor_version=cfg.predictor_version, base_ver=0,
        base_digest=state_digest(self.s0), resulting_state=self.s1.copy(),
        resulting_digest=state_digest(self.s1), delta_vec=None,
        pending_residual=np.zeros(self.N), wire_bytes=t._full_wire_bytes(),
        created_ms=0.0, state_origin_ms=0.0,
    )
    t.active_pkt = stale_ckpt
    t._push(10.0, "DATA_ARRIVAL", {"seq": 5, "attempt": 1, "pkt": stale_ckpt})
    t.advance_until(100.0)
    self.assertEqual(t.rx_recovery_epoch, 2)
    self.assertIn("EPOCH_MISMATCH", t.nack_reasons)

  def test_retry_exhaustion_abandons_cleanly(self):
    cfg = TransportConfig(data_loss=1.0, ack_loss=0.0, rto_ms=20.0, max_retries=3)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=4)
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    t.advance_until(500.0)
    self.assertEqual(t.data_attempts, 4)
    self.assertEqual(t.retransmissions, 3)
    self.assertIsNone(t.active_pkt)
    self.assertFalse(t.is_synced())
    self.assertTrue(t.recovery_required)
    self.assertEqual(t.recovery_reason, "RETRY_EXHAUSTED")
    self.assertGreater(t.unsync_time_ms, 0.0)
    self.assertGreater(t.time_integrated_distortion, 0.0)

  def test_checkpoint_resets_predictor_history(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=10)
    t.rx_anchor = self.s1.copy()
    t.rx_prev_anchor = self.s0.copy()
    checkpoint = self.s1 + 0.02
    self.assertTrue(t.submit_update(0.0, checkpoint, 0.0, mode="FullSync", force_checkpoint=True))
    t.advance_until(200.0)
    self.assertTrue(t.is_synced())
    np.testing.assert_array_equal(t.tx_anchor, t.rx_anchor)
    np.testing.assert_array_equal(t.tx_prev_anchor, t.rx_prev_anchor)
    next_state = checkpoint + 0.01
    self.assertTrue(t.submit_update(210.0, next_state, 210.0, mode="SparseDelta", k_val=self.N))
    t.advance_until(500.0)
    self.assertTrue(t.is_synced())

  def test_nack_automatically_forces_checkpoint(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=11)
    t.rx_anchor = self.s1.copy()
    t.rx_ver = 99
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    t.advance_until(200.0)
    self.assertTrue(t.recovery_required)
    self.assertEqual(t.recovery_reason, "BASE_VERSION_MISMATCH")
    self.assertIsNone(t.active_pkt)
    target = self.s1 + 0.02
    self.assertTrue(t.submit_update(210.0, target, 210.0, mode="SparseDelta", k_val=16))
    self.assertIsNotNone(t.active_pkt)
    self.assertEqual(t.active_pkt.kind, "FullSync")
    t.advance_until(500.0)
    self.assertTrue(t.is_synced())
    self.assertFalse(t.recovery_required)

  def test_abandoned_packet_cannot_apply_late(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=12)
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=self.N))
    pkt = t.active_pkt
    self.assertIsNotNone(pkt)
    before = t.rx_anchor.copy()
    pkt.abandoned = True
    t.active_pkt = None
    t._push(100.0, "DATA_ARRIVAL", {"seq": pkt.seq, "attempt": 1, "pkt": pkt})
    t.advance_until(150.0)
    np.testing.assert_array_equal(t.rx_anchor, before)
    self.assertEqual(t.rx_ver, 0)

  def test_lost_checkpoint_ack_is_recovered_by_duplicate(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0, rto_ms=40.0, max_retries=3)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=13)
    original = t.link.sample_rev
    calls = {"count": 0}
    def drop_first_ack(seq, attempt, is_nack):
      owd, _ = original(seq, attempt, is_nack)
      if not is_nack:
        calls["count"] += 1
        return owd, calls["count"] == 1
      return owd, False
    t.link.sample_rev = drop_first_ack
    target = self.s1 + 0.03
    self.assertTrue(t.submit_update(0.0, target, 0.0, mode="FullSync", force_checkpoint=True))
    t.advance_until(300.0)
    self.assertTrue(t.is_synced())
    self.assertGreaterEqual(t.duplicate_acks_resent, 1)
    self.assertEqual(t.tx_recovery_epoch, t.rx_recovery_epoch)

  def test_retry_exhaustion_then_forced_fullsync_recovers(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0, rto_ms=20.0, max_retries=2)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=21)
    orig_fwd = t.link.sample_fwd
    def drop_all_initial(seq, attempt):
      owd, _ = orig_fwd(seq, attempt)
      return owd, seq == 1
    t.link.sample_fwd = drop_all_initial
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    t.advance_until(200.0)
    self.assertTrue(t.recovery_required)
    self.assertEqual(t.recovery_reason, "RETRY_EXHAUSTED")
    self.assertIsNone(t.active_pkt)
    self.assertTrue(t.submit_update(210.0, self.s1, 210.0, mode="SparseDelta", k_val=16))
    self.assertIsNotNone(t.active_pkt)
    self.assertEqual(t.active_pkt.kind, "FullSync")
    t.advance_until(400.0)
    self.assertTrue(t.is_synced())
    self.assertFalse(t.recovery_required)

  def test_stale_or_mismatched_nack_ignored_while_active_packet_present(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=22)
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    pkt = t.active_pkt
    self.assertIsNotNone(pkt)
    t._push(5.0, "NACK_ARRIVAL", {
        "seq": pkt.seq + 99, "epoch": pkt.epoch,
        "recovery_epoch": pkt.recovery_epoch,
        "checkpoint_seq": pkt.checkpoint_seq, "base_ver": pkt.base_ver,
        "base_digest": pkt.base_digest, "applied_ver": 0,
        "resulting_state": None, "resulting_digest": state_digest(self.s0),
        "reason": "BASE_VERSION_MISMATCH", "receiver_epoch": 0,
        "receiver_recovery_epoch": 0,
    })
    t.advance_until(10.0)
    self.assertIs(t.active_pkt, pkt)
    self.assertFalse(pkt.abandoned)
    self.assertFalse(t.recovery_required)

  def test_sparse_ack_with_wrong_checkpoint_seq_ignored(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=23)
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=self.N))
    pkt = t.active_pkt
    self.assertIsNotNone(pkt)
    pred = self.s0 + cfg.hint_gain * (self.s0 - self.s0)
    res_vec = self.s1 - pred
    q_levels = 2 ** (cfg.b_delta - 1) - 1
    q_step = max(float(np.max(np.abs(res_vec))), 1e-12) / q_levels
    d_vec = np.round(res_vec / q_step) * q_step
    res_state = pred + d_vec
    t._push(5.0, "ACK_ARRIVAL", {
        "seq": pkt.seq, "epoch": pkt.epoch,
        "recovery_epoch": pkt.recovery_epoch,
        "checkpoint_seq": pkt.checkpoint_seq + 1,
        "base_ver": pkt.base_ver, "base_digest": pkt.base_digest,
        "applied_ver": pkt.seq, "resulting_state": res_state,
        "resulting_digest": state_digest(res_state), "reason": "",
        "receiver_epoch": pkt.epoch,
        "receiver_recovery_epoch": pkt.recovery_epoch,
    })
    t.advance_until(10.0)
    self.assertFalse(pkt.acked)
    self.assertEqual(t.tx_ver, 0)

  def test_fullsync_blocked_when_unsupported_predictor_version(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=24)
    self.assertTrue(t.submit_update(0.0, self.s1, 0.0, mode="SparseDelta", k_val=16))
    pkt = t.active_pkt
    self.assertIsNotNone(pkt)
    t._push(5.0, "NACK_ARRIVAL", {
        "seq": pkt.seq, "epoch": pkt.epoch,
        "recovery_epoch": pkt.recovery_epoch,
        "checkpoint_seq": pkt.checkpoint_seq,
        "base_ver": pkt.base_ver, "base_digest": pkt.base_digest,
        "applied_ver": 0, "resulting_state": None,
        "resulting_digest": state_digest(self.s0),
        "reason": "UNSUPPORTED_PREDICTOR_VERSION",
        "receiver_epoch": 0, "receiver_recovery_epoch": 0,
    })
    with self.assertRaises(RuntimeError):
      t.advance_until(10.0)
    with self.assertRaises(RuntimeError):
      t.submit_update(20.0, self.s1, 20.0, mode="FullSync", force_checkpoint=True)

  def test_is_synced_false_when_prev_anchor_differs(self):
    cfg = TransportConfig(data_loss=0.0, ack_loss=0.0, nack_loss=0.0)
    t = ReliableNeuraleseV11(self.s0, cfg, seed=25)
    self.assertTrue(t.is_synced())
    t.tx_anchor = self.s1.copy()
    t.rx_anchor = self.s1.copy()
    t.tx_prev_anchor = self.s0.copy()
    t.rx_prev_anchor = self.s1.copy()
    self.assertFalse(t.is_synced())


if __name__ == "__main__":
  unittest.main()