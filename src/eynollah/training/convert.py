import os
from pathlib import Path
from shutil import copy2
import logging
import json

import click

@click.command(context_settings=dict(
    help_option_names=['-h', '--help'],
    show_default=True))
@click.option(
    "--rebuild",
    "-r",
    help="build new model from code and then load existing weights "
    "(requires input in SavedModel directory format with config.json present)",
    is_flag=True
)
@click.option(
    "--format",
    "-f",
    "format_",
    help="data format to convert to",
    type=click.Choice(["hdf5", "keras", "tf", "tf-serving", "onnx"]),
    default="tf"
)
@click.option(
    "--in",
    "-i",
    "in_",
    help="path to input model (file in hdf5 / keras format, or directory in tf format)",
    required=True,
    type=click.Path(exists=True, dir_okay=True)
)
@click.option(
    "--out",
    "-o",
    help="path to output model  (file in hdf5 / keras / onnx format, or directory in tf / tf-serving format)",
    required=True,
    type=click.Path(exists=False, dir_okay=True)
)
def convert_cli(rebuild, format_, in_, out):
    """
    convert models for inference

    Load model from path, optionally by rebuilding, convert to output format and write model to path.
    """
    os.environ['TF_USE_LEGACY_KERAS'] = '1' # avoid Keras 3 after TF 2.15
    from ocrd_utils import tf_disable_interactive_logs
    tf_disable_interactive_logs()

    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.models import Model as KerasModel
    
    model_path = Path(in_)
    config_path = model_path / "config.json"
    if model_path.is_dir():
        assert (model_path / "keras_metadata.pb").exists(), (
            "input directory must be Keras model in SavedModel format")
    if rebuild:
        from .train import ex
        from .models import get_model

        assert config_path.exists(), (
            "rebuilding requires input model in SavedModel format with config.json")

        # merge defaults with existing config file
        ex.add_config(str(config_path))
        # some models deviate between training and inference
        ex.add_config(inference=True)
        # OCR models: make sure the local vocab file gets re-used, if available
        characters_txt_file = model_path / "characters_org.txt"
        if characters_txt_file.exists():
            with open(characters_txt_file, "r") as voc_file:
                voc = json.load(voc_file)
            ex.add_config(characters_txt_file=characters_txt_file)
            ex.add_config(n_classes=len(voc) + 3)
        # just retrieve final config (via pseudo-run)
        ex.main(lambda: 0)
        config = ex.run(options={'--loglevel': 'ERROR'}).config
        # use the config to capture the model builder
        model = get_model(config, logging.root)
        model.load_weights(model_path).assert_existing_objects_matched().expect_partial()
    else:
        from .models import cnn_rnn_ocr_model4inference
        from ..patch_encoder import Patches, PatchEncoder, PatchEmbed

        model = load_model(model_path, compile=False,
                           custom_objects=dict(Patches=Patches,
                                               PatchEncoder=PatchEncoder,
                                               PatchEmbed=PatchEmbed))

        if isinstance(model, KerasModel):
            # cnn-rnn-ocr task deviates between training and inference
            model = cnn_rnn_ocr_model4inference(model, model_path)

    if format_ in ["hdf5", "keras", "tf"]:
        kwargs = {"save_format": {"hdf5": "h5"}.get(format_, format_)}
        if format_ != "keras":
            kwargs["include_optimizer"] = False
        model.save(out, **kwargs)
    elif format_ == "tf-serving":
        model.export(out)
    elif format_ == "onnx":
        import tf2onnx
        import onnx
        tf2onnx.convert.from_keras(model, opset=24, output_path=out)
        model = onnx.load(out)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, out)
    else:
        raise ValueError("unknown output format '%s'" % format_)

    # copy config.json if possible
    if config_path.exists() and format_ in ['tf', 'tf-serving']:
        copy2(config_path, Path(out) / config_path.name)

def tempscale_onnx(path_in, path_out, temperature=1.0):
    import onnx
    model = onnx.load(path_in)
    softmax = next(n for n in model.graph.node if n.op_type == "Softmax")
    logits = softmax.input[0]
    temp = onnx.helper.make_tensor(
        "temperature", onnx.TensorProto.FLOAT, [1], [temperature])
    model.graph.initializer.append(temp)
    div = onnx.helper.make_node(
        "Div",
        inputs=[logits, "temperature"],
        outputs=["scaled_logits"],
        name="temperature_div")
    softmax.input[0] = "scaled_logits"
    idx = next(i for i, node in enumerate(model.graph.node) if node is softmax)
    model.graph.node.insert(idx, div)
    onnx.save(model, path_out)

def tempscale_keras(path_in, path_out, temperature=1.0):
    os.environ['TF_USE_LEGACY_KERAS'] = '1' # avoid Keras 3 after TF 2.15
    from ocrd_utils import tf_disable_interactive_logs
    tf_disable_interactive_logs()
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.models import load_model

    def _is_softmax_act(act):
        """Check if an activation attribute refers to softmax."""
        if act is None:
            return False
        if isinstance(act, str):
            return act in ('softmax', 'softmax_v2')  # 'softmax_v2' from TF 2.x serialization
        # It's a function — compare by identity
        return act is tf.nn.softmax or act is tf.keras.activations.softmax

    def find_softmax_layer(model):
        """
        Returns (logits_layer, mode) where:
          mode='separate' → logits_layer.output IS the logits (use sub-model trick)
          mode='baked'    → logits_layer has softmax as its activation (needs rebuild)
        """
        for i, layer in enumerate(model.layers):
            # Case 1: Dedicated Softmax layer
            if isinstance(layer, layers.Softmax):
                return model.layers[i - 1], 'separate'
            # Case 2: Activation('softmax')
            if isinstance(layer, layers.Activation) and _is_softmax_act(layer.activation):
                return model.layers[i - 1], 'separate'
            # Case 3: Any forward layer with softmax baked in (Dense, Conv2D, etc.)
            if hasattr(layer, 'activation') and _is_softmax_act(layer.activation):
                return layer, 'baked'
        raise ValueError("No softmax layer found in model")

    model = load_model(path_in, compile=False)
    layer, mode = find_softmax_layer(model)
    if mode == 'baked':
        # softmax is inside the layer (e.g. Dense(10, activation='softmax'))
        cfg = layer.get_config()
        cfg['activation'] = None
        # re-instantiate
        linear = type(layer).from_config(cfg)
        linear.build(layer.input_shape)
        linear.set_weights(layer.get_weights())
        # call the linear layer on the sub-model output
        logits = linear(layer.input)
    else:
        logits = layer.output
    # add new softmax
    # as 2nd input paramter: layers.Divide()([logits, temp]) ...
    scaling = layers.Rescaling(1. / temperature)
    softmax = layers.Softmax()
    model = Model(inputs=model.inputs, outputs=softmax(scaling(logits)))
    kwargs = {}
    if Path(path_in).is_dir():
        kwargs['save_format'] = 'tf'
    model.save(path_out, **kwargs)

@click.command(context_settings=dict(
    help_option_names=['-h', '--help'],
    show_default=True))
@click.option(
    "--in",
    "-i",
    "in_",
    help="path to input model (file in hdf5 / keras format, or directory in tf format)",
    required=True,
    type=click.Path(exists=True, dir_okay=True)
)
@click.option(
    "--out",
    "-o",
    help="path to output model  (file in hdf5 / keras / onnx format, or directory in tf format)",
    required=True,
    type=click.Path(exists=False, dir_okay=True)
)
@click.option(
    "--temp",
    "-T",
    help="temperature to use in the softmax (i.e. logits divisor)",
    default=1.0,
    type=click.FloatRange(min=0.0)
)
def tempscale_cli(in_, out, temp):
    """
    modify models by re-scaling the input to softmax

    Load model from path, add rescaling and write model to path.
    """
    assert in_.endswith('.onnx') == out.endswith('.onnx')
    if in_.endswith('.onnx'):
        tempscale_onnx(in_, out, temperature=temp)
    else:
        tempscale_keras(in_, out, temperature=temp)
