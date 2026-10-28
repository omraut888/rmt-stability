"""Per-window NLL on the frozen eval set (configs/eval.json) for H5 (Amendment 4, A4.4).

The eval set is the wikitext-103 test split at the pinned dataset revision: its
rows joined with "\\n\\n", tokenised with the pinned Pythia tokenizer (no special
tokens), and cut into the first 200 non-overlapping 512-token windows; a final
partial window is dropped. NLL(w) is the mean NLL of window w's 511 next-token
predictions. Models run on MPS (CPU if MPS is unavailable), float32, in batches
of whole windows (no padding: every window is full length). Batch size is not
part of the registered design; run_h5.py fixes it per model and records it.

Hidden-state caching for per-unit evals: changing a matrix in layer L leaves the
residual stream entering L unchanged, so that stream is computed once on the
unmodified model (Evaluator.stream) and the forward pass reruns from L
(Evaluator.nll_from). Evaluator.nll is the uncached full forward pass.

Usage: python scripts/eval_ppl.py --model 70m --checkpoint step143000
prints the unmodified model's mean NLL and perplexity.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, GPTNeoXForCausalLM
from transformers.models.gpt_neox.modeling_gpt_neox import create_causal_mask

ROOT = Path(__file__).resolve().parents[1]
EVAL_CONFIG = ROOT / "configs" / "eval.json"


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def eval_tokens(config_path=EVAL_CONFIG):
    """(n_windows x length) int64 token windows of the frozen eval set."""
    cfg = json.loads(Path(config_path).read_text())
    ds, tk, win = cfg["dataset"], cfg["tokenizer"], cfg["windows"]
    if not (win["stride"] == win["length"] and win["overlap"] == "none" and win["selection"] == "first"
            and win["drop_last_partial"]):
        raise ValueError(f"unsupported window spec {win}")
    path = hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"])
    text = ds["join"].join(pq.read_table(path, columns=[ds["text_field"]]).column(ds["text_field"]).to_pylist())
    tok = AutoTokenizer.from_pretrained(tk["repo"], revision=tk["revision_sha"])
    tok.model_max_length = 10 ** 9  # the whole split is tokenised at once, then cut into windows
    ids = tok(text, add_special_tokens=tk["add_special_tokens"])["input_ids"]
    L, n = win["length"], win["n_windows"]
    if len(ids) < L * n:
        raise ValueError(f"{len(ids)} tokens, fewer than {n} windows of {L}")
    return torch.tensor(ids[: L * n], dtype=torch.long).view(n, L)


def tokens_sha256(tokens):
    return hashlib.sha256(tokens.numpy().astype(np.int64).tobytes()).hexdigest()


def load_model(model, rev, device=None):
    m = GPTNeoXForCausalLM.from_pretrained(f"EleutherAI/pythia-{model}", revision=rev, local_files_only=True,
                                           dtype=torch.float32)
    return m.to(device or default_device()).eval()


class Evaluator:
    """Per-window NLL of `model` on `tokens` (n_windows x length), `batch_size` windows at a time."""

    def __init__(self, model, tokens, batch_size=1):
        self.model, self.base = model, model.gpt_neox
        self.device = next(model.parameters()).device
        self.tokens, self.batch_size = tokens.to(self.device), batch_size
        self.batches = self.tokens.split(batch_size)
        self._stream_layer, self._stream = None, None

    def _logits_nll(self, h, x):
        """Per-window mean NLL of a batch from its final-LayerNorm hidden states."""
        logits = self.model.get_output_embeddings()(h[:, :-1])
        nll = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), reduction="none")
        return nll.view(len(x), -1).mean(1)

    def _layers(self, h, start, stop=None):
        """Run layers [start, stop) on the residual stream h, as GPTNeoXModel.forward does."""
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        mask = create_causal_mask(config=self.base.config, inputs_embeds=h, attention_mask=None,
                                  past_key_values=None, position_ids=pos)
        pe = self.base.rotary_emb(h, position_ids=pos)
        for layer in self.base.layers[start:stop]:
            h = layer(h, attention_mask=mask, position_ids=pos, layer_past=None, use_cache=False,
                      position_embeddings=pe)
        return h

    @torch.inference_mode()
    def nll(self):
        """Uncached: the model's own full forward pass per batch."""
        out = [self._logits_nll(self.base(input_ids=x, use_cache=False).last_hidden_state, x)  # includes final LN
               for x in self.batches]
        return torch.cat(out).cpu().double().numpy()

    @torch.inference_mode()
    def stream(self, layer):
        """Residual stream entering `layer` for every batch, computed on the model as it is now.

        Call it on the unmodified model. Advancing to a later layer reuses the
        cached stream; going back recomputes from the embeddings.
        """
        if self._stream_layer is None or layer < self._stream_layer:
            self._stream = [self.base.emb_dropout(self.base.embed_in(x)) for x in self.batches]
            self._stream_layer = 0
        if layer > self._stream_layer:
            self._stream = [self._layers(h, self._stream_layer, layer) for h in self._stream]
            self._stream_layer = layer
        return self._stream

    @torch.inference_mode()
    def nll_from(self, layer):
        """Cached: rerun from `layer` on the stored stream entering it (see stream)."""
        if self._stream_layer != layer:
            raise RuntimeError(f"stream cached for layer {self._stream_layer}, not {layer}; call stream({layer})"
                               " on the unmodified model first")
        out = [self._logits_nll(self.base.final_layer_norm(self._layers(h, layer)), x)
               for h, x in zip(self._stream, self.batches)]
        return torch.cat(out).cpu().double().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()
    tokens = eval_tokens()
    ev = Evaluator(load_model(args.model, args.checkpoint, args.device), tokens, args.batch_size)
    nll = ev.nll()
    print(f"pythia-{args.model}@{args.checkpoint} on {ev.device}: {len(nll)} windows, tokens sha256 "
          f"{tokens_sha256(tokens)[:16]}, mean NLL {nll.mean():.5f}, perplexity {np.exp(nll.mean()):.3f}")


if __name__ == "__main__":
    main()
