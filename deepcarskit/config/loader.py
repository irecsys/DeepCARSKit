"""Parse safe YAML with scientific notation and duplicate-key checks."""
import re
import yaml

from .schema import ConfigError


class ConfigLoader(yaml.SafeLoader):
    """Extend the safe YAML loader to recognize RecBole-style floats."""
    def construct_mapping(self, node, deep=False):
        """Build a mapping while rejecting non-string keys and conflicting repeats.

        Args:
            node (MappingNode): YAML representation of a mapping.
            deep (bool): Construct nested objects immediately when True. Defaults to
                ``False``.

        Returns:
            dict: Constructed YAML mapping.

        Raises:
            ConfigError: A key has the wrong type or conflicting values.
        """
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str):
                raise ConfigError(f"Expected a string key on line {key_node.start_mark.line + 1}")
            value = self.construct_object(value_node, deep=True)
            if key in result and (type(result[key]) is not type(value) or result[key] != value):
                raise ConfigError(f"Conflicting definitions of {key} on line {key_node.start_mark.line + 1}")
            result[key] = value
        return result


# PyYAML's built-in decimal resolver misses exponents such as 1e-3 and 1.2E3.
ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def load_yaml(stream):
    """Parse one configuration document or command-line value.

    Args:
        stream (str or file): YAML text or a readable stream.

    Returns:
        object: Python scalar, sequence, mapping or None for an empty document.

    Raises:
        ConfigError: The document is malformed or has conflicting keys.
    """
    try:
        return yaml.load(stream, Loader=ConfigLoader)
    except yaml.YAMLError as error:
        raise ConfigError(str(error)) from error
