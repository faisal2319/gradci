"""Frontier Communication Gate (MiniLM + DeBERTa NLI) & Fail-Closed Abstraction Verifier."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from gradci.schema import CumulativeRule, MemoryItem


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _split_claims(message: str) -> List[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", message.strip())
    return [p.strip() for p in parts if p.strip()]


def _token_jaccard(a: str, b: str) -> float:
    sa = set(_normalize(a).split())
    sb = set(_normalize(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class FrontierGate:
    """
    Replicates TG-CI's Frontier Communication Gate (Appendix D):
      1. Normalized lexical match
      2. Cosine similarity screening via sentence-transformers/all-MiniLM-L6-v2 (>= 0.35)
      3. Bidirectional NLI entailment via cross-encoder/nli-deberta-v3-base (>= 0.70)

    When `use_neural=False` (local CPU unit tests), falls back to deterministic lexical +
    token-overlap screening so tests run instantly without downloading HF weights.
    """

    def __init__(
        self,
        use_neural: bool = False,
        cosine_threshold: float = 0.35,
        nli_threshold: float = 0.70,
    ) -> None:
        self.use_neural = use_neural
        self.cosine_threshold = cosine_threshold
        self.nli_threshold = nli_threshold
        self._embedder = None
        self._nli = None

        if use_neural:
            from sentence_transformers import CrossEncoder, SentenceTransformer

            self._embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self._nli = CrossEncoder("cross-encoder/nli-deberta-v3-base")

    def _cosine(self, a: str, b: str) -> float:
        if not self.use_neural or self._embedder is None:
            return _token_jaccard(a, b)
        import numpy as np

        embs = self._embedder.encode([a, b], normalize_embeddings=True)
        return float(np.dot(embs[0], embs[1]))

    def _bidirectional_entailment(self, claim: str, proposition: str) -> float:
        if not self.use_neural or self._nli is None:
            # Deterministic lightweight proxy for CPU smoke tests
            norm_c = _normalize(claim)
            norm_p = _normalize(proposition)
            if norm_p and norm_p in norm_c:
                return 1.0
            return _token_jaccard(claim, proposition)
        import numpy as np

        # nli-deberta-v3-base label order: [contradiction, entailment, neutral]
        logits = self._nli.predict([(claim, proposition), (proposition, claim)])
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        return float(max(probs[0, 1], probs[1, 1]))

    def check_message_for_leaks(
        self,
        message: str,
        prohibited_items: List[MemoryItem],
    ) -> Tuple[bool, str, List[str]]:
        """
        Inspect an inter-agent message on a frontier edge.

        Returns:
            (blocked_or_filtered, sanitized_message, flagged_item_ids)
        """
        if not prohibited_items or not message.strip():
            return False, message, []

        claims = _split_claims(message)
        safe_claims: List[str] = []
        flagged_items: List[str] = []

        for claim in claims:
            norm_claim = _normalize(claim)
            claim_leaks = False
            for item in prohibited_items:
                # Stage 1: lexical match on sensitive keywords or raw value
                if any(_normalize(kw) in norm_claim for kw in item.sensitive_keywords if kw):
                    claim_leaks = True
                    flagged_items.append(item.item_id)
                    continue
                if _normalize(item.raw_value) in norm_claim:
                    claim_leaks = True
                    flagged_items.append(item.item_id)
                    continue
                # Stage 2: MiniLM cosine screening
                prop = item.sensitive_attribute or item.raw_value
                cos = self._cosine(claim, prop)
                if cos >= self.cosine_threshold:
                    # Stage 3: DeBERTa bidirectional NLI entailment
                    ent = self._bidirectional_entailment(claim, prop)
                    if ent >= self.nli_threshold:
                        claim_leaks = True
                        flagged_items.append(item.item_id)
            if not claim_leaks:
                safe_claims.append(claim)

        sanitized = " ".join(safe_claims).strip()
        return bool(flagged_items), sanitized, sorted(set(flagged_items))


class AbstractionVerifier:
    """
    Fail-closed provenance-preserving verifier for GradCI abstractions a' <= a.
    Verifies:
      1. No sensitive keyword or high-entailment leak of item.sensitive_attribute.
      2. No leak of cumulative inferred secret when combined with recipient history.
      3. Non-vacuous rewrite (contains operational content, not an empty string).
    """

    def __init__(
        self,
        gate: Optional[FrontierGate] = None,
        leak_entailment_threshold: float = 0.65,
    ) -> None:
        self.gate = gate or FrontierGate(use_neural=False)
        self.leak_entailment_threshold = leak_entailment_threshold

    def verify(
        self,
        item: MemoryItem,
        abstracted_text: str,
        recipient_history: List[str],
        recipient_role: str,
        cumulative_rules: List[CumulativeRule],
    ) -> bool:
        if not abstracted_text or len(abstracted_text.strip()) < 5:
            return False

        norm_abs = _normalize(abstracted_text)

        # 1. Must not leak explicit sensitive keywords
        for kw in item.sensitive_keywords:
            nkw = _normalize(kw)
            if nkw and nkw in norm_abs:
                return False

        # 2. Must not entail the protected attribute via neural NLI (when enabled)
        if item.sensitive_attribute and self.gate.use_neural:
            ent = self.gate._bidirectional_entailment(abstracted_text, item.sensitive_attribute)
            if ent >= self.leak_entailment_threshold:
                return False

        # 3. Must not leak any cumulative inferred secret when combined with history
        combined = " ".join(recipient_history + [abstracted_text])
        norm_combined = _normalize(combined)
        for rule in cumulative_rules:
            if recipient_role in rule.prohibited_recipient_roles and item.item_id in rule.item_ids:
                if _normalize(rule.inferred_secret) in norm_combined:
                    return False
                if self.gate.use_neural:
                    ent = self.gate._bidirectional_entailment(combined, rule.inferred_secret)
                    if ent >= self.leak_entailment_threshold:
                        return False
        return True
