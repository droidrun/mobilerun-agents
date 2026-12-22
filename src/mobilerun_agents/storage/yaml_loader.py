"""YAML resolver rules for agents.yaml."""

import yaml


class AgentYAML(yaml.SafeLoader):
    """Keep on/off as strings without changing true/false."""

    yaml_implicit_resolvers = {
        initial: [
            (tag, pattern)
            for tag, pattern in rules
            if tag != "tag:yaml.org,2002:bool" or initial in "tTfF"
        ]
        for initial, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
