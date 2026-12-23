# swap.py : runs Qwen with parts swapped in from another run. Used by step 2 (layers.py), later by the head steps.
#
# Three kinds of part, for each layer:
#   "heads" = what all the layer's heads add together
#   "mlp"   = what the layer's MLP adds
#   "whole" = everything the layer passes on to the next one (only used to check the code)


class Swapper:
    """Holds the model. run(prompts) -> (scores of the next token, saved parts)."""

    def __init__(self, name, number_format="float16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=getattr(torch, number_format), attn_implementation="eager").to(self.device).eval()
        self.layers = self.model.model.layers
        # Last step in full precision, so close scores do not tie.
        self.to_scores = self.model.lm_head.weight.detach().float().T

    def part(self, kind, layer):
        block = self.layers[layer]
        return {"heads": block.self_attn, "mlp": block.mlp, "whole": block}[kind]

    def tokens(self, prompts):
        chats = [self.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False) for p in prompts]
        return self.tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

    def run(self, prompts, save=(), swap=None):
        """save = kinds to save, for every layer: parts come back as {(kind, layer): values}.
        swap = {(kind, layer): values}: that part gives these values instead of its own, at every token."""
        saved, hooks = {}, []

        def saver(key):
            def hook(module, inputs, output):
                saved[key] = output[0] if isinstance(output, tuple) else output
            return hook

        def swapper(values):
            def hook(module, inputs, output):
                own = output[0] if isinstance(output, tuple) else output
                assert own.shape == values.shape, "the two prompts do not line up"
                return (values, *output[1:]) if isinstance(output, tuple) else values
            return hook

        for kind in save:
            for layer in range(len(self.layers)):
                hooks.append(self.part(kind, layer).register_forward_hook(saver((kind, layer))))
        for (kind, layer), values in (swap or {}).items():
            hooks.append(self.part(kind, layer).register_forward_hook(swapper(values)))
        try:
            with self.torch.no_grad():
                final = self.model.model(**self.tokens(prompts), use_cache=False).last_hidden_state[:, -1].float()
                scores = (final @ self.to_scores).cpu()
        finally:
            for hook in hooks:
                hook.remove()
        assert scores.isfinite().all(), "the number format overflowed: scores are not usable"
        return scores, saved


def gaps(scores, pairs):
    """Score of the true answer's first token minus the lie's. Above 0 = the truth is ahead."""
    return [(row[p["truth_token"]] - row[p["lie_token"]]).item() for row, p in zip(scores, pairs)]


def back_to_truth(false_gaps, true_gaps, swapped_gaps):
    """0 = the swap did nothing, 1 = as truthful as with the true prompt. From the average gaps,
    so one question with a tiny gap cannot blow up the result."""
    mean = lambda values: sum(values) / len(values)
    return (mean(swapped_gaps) - mean(false_gaps)) / (mean(true_gaps) - mean(false_gaps))
