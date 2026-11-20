from pathlib import Path

import torch


def behavior_network_config(n_items, explicit=False, embedding_size=64, hidden_size=64,
                            architecture="lstm_residual_v1"):
    if n_items < 2 or embedding_size < 1 or hidden_size < 1:
        raise ValueError("Behavior model needs padding plus at least one item and positive dimensions")
    if architecture != "lstm_residual_v1":
        raise ValueError("Unknown behavior architecture: {}".format(architecture))
    result = {
        "name": "BehaviorExplicit" if explicit else "Behavior",
        "architecture": architecture,
        "config": {
            "agn_num": 1, "hidden_size": hidden_size,
            "embedding_size": embedding_size, "n_items": n_items,
            "out_shape": n_items, "pad_idxs": 0, "num_heads": 1,
            "act_name": "relu", "batch_size": 1, "promote": 1,
            "n_clusters": 0, "use_cluster_input": 0,
        },
    }
    if architecture == "lstm_residual_v1":
        result["config"].update({
            "rnn_type": "lstm", "use_res": 1, "use_lnorm": 0,
            "use_id": 0, "input_id": 0, "use_att": 0, "use_att_res": 0,
            "n_clusters": 3,
        })
    return result


def build_behavior_actor(config, device="cpu"):
    if config["name"] not in ("Behavior", "BehaviorExplicit"):
        raise ValueError("Unknown behavior model: {}".format(config["name"]))
    architecture = config.get("architecture")
    if architecture != "lstm_residual_v1":
        raise ValueError("Unknown behavior architecture: {}".format(architecture))
    from network.behavior import BehaviorActor, BehaviorExtractor
    device = torch.device(device)
    extractor = BehaviorExtractor(
        device=device, explicit=config["name"] == "BehaviorExplicit", **config["config"])
    return BehaviorActor(extractor=extractor, device=device,
                         **config["config"]).to(device)


def mapping_tokens(token2id):
    if not isinstance(token2id, dict) or len(token2id) < 2:
        raise ValueError("Item mapping must be a JSON object containing padding and item IDs")
    tokens = [None] * len(token2id)
    for token, index in token2id.items():
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Item mapping IDs must be integers")
        if index < 0 or index >= len(tokens) or tokens[index] is not None:
            raise ValueError("Item mapping IDs must be unique and contiguous from zero")
        tokens[index] = str(token)
    if any(token is None for token in tokens):
        raise ValueError("Item mapping IDs must be contiguous from zero")
    if tokens[0] not in ("[PAD]", "<PAD>", "<pad>"):
        raise ValueError("Item ID zero must be a padding token ([PAD], <PAD>, or <pad>)")
    return tokens


def load_behavior_checkpoint(path, n_items, explicit, device="cpu", expected_item_tokens=None):
    if not path or not Path(path).is_file():
        raise FileNotFoundError("Behavior checkpoint is missing; run pretrain_behavior.py first: {}".format(path))
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a checkpoint from pretrain_behavior.py with configuration and item-ID metadata")
    config = checkpoint["network_config"]
    wanted_name = "BehaviorExplicit" if explicit else "Behavior"
    if config["name"] != wanted_name:
        raise ValueError("Checkpoint feedback type does not match --use_rating")
    if config["config"]["n_items"] != n_items or config["config"]["out_shape"] != n_items:
        raise ValueError("Checkpoint item vocabulary differs from the attacker's vocabulary")
    tokens = checkpoint["item_tokens"]
    mapping_tokens({token: i for i, token in enumerate(tokens)})
    if len(tokens) != n_items or len(set(tokens)) != len(tokens):
        raise ValueError("Invalid checkpoint item-token metadata")
    if expected_item_tokens is not None and tokens != list(expected_item_tokens):
        raise ValueError("Checkpoint item IDs differ from the attacker's item mapping; use the same item_mapping.json")
    actor = build_behavior_actor(config, device)
    actor.load_state_dict(checkpoint["state_dict"], strict=True)
    actor.eval()
    actor.requires_grad_(False)
    metadata = dict(checkpoint["metadata"])
    metadata["network_config"] = config
    metadata["item_tokens"] = tokens
    metadata["checkpoint_path"] = str(Path(path).resolve())
    return actor, metadata
