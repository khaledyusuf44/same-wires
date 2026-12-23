# headswap.py : swaps single heads between two runs. Used by step 3 (heads.py) and the final tests.
#
# To save time, a swap in layer 19 does not run layers 0 to 18 again: nothing changed there.

from swap import Swapper


class HeadSwapper(Swapper):
    """start(prompts) runs the model once and keeps what is needed. swap(...) reruns it with heads replaced."""

    def start(self, prompts):
        """Returns {"scores", "ids", "inputs": what goes into each layer, "heads": every head's output, ...}."""
        batch, inputs, heads, hooks, extra = self.tokens(prompts), [], [], [], {}

        def keep_input(module, args, kwargs):
            inputs.append(args[0] if args else kwargs["hidden_states"])
            extra.update({k: v for k, v in kwargs.items() if k != "hidden_states"})

        for layer in self.layers:
            hooks.append(layer.register_forward_pre_hook(keep_input, with_kwargs=True))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda module, args: heads.append(args[0])))
        try:
            with self.torch.no_grad():
                final = self.model.model(**batch, use_cache=False).last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
        return {"scores": self.scores(final), "ids": batch["input_ids"], "inputs": inputs, "heads": heads, "extra": extra}

    def scores(self, final):
        scores = (final[:, -1].float() @ self.to_scores).cpu()
        assert scores.isfinite().all(), "the number format overflowed: scores are not usable"
        return scores

    def swap(self, run, other, chosen, skip_word):
        """run again, with the chosen heads taken from `other`. chosen = {layer: [heads]}.
        skip_word: leave the changed word alone, swap at every other token."""
        assert run["ids"].shape == other["ids"].shape, "the two prompts do not line up"
        changed = run["ids"] != other["ids"]
        assert (changed.sum(1) <= 1).all(), "the prompts differ by more than one word"
        width = self.layers[0].self_attn.head_dim
        hooks = []

        def replacer(layer, heads):
            pick = self.torch.zeros(run["heads"][layer].shape[-1], dtype=self.torch.bool, device=run["ids"].device)
            for h in heads:
                pick[h * width:(h + 1) * width] = True
            where = pick[None, None, :].expand_as(run["heads"][layer])
            if skip_word:
                where = where & ~changed[:, :, None]
            return lambda module, args: (self.torch.where(where, other["heads"][layer], args[0]),)

        for layer, heads in chosen.items():
            hooks.append(self.layers[layer].self_attn.o_proj.register_forward_pre_hook(replacer(layer, heads)))
        first = min(chosen)
        try:
            with self.torch.no_grad():
                values = run["inputs"][first]
                for layer in self.layers[first:]:
                    values = layer(values, **run["extra"])
                return self.scores(self.model.model.norm(values))
        finally:
            for hook in hooks:
                hook.remove()
