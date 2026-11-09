"""Compose explicit resident cases under the shared task-boundary collector."""

from __future__ import annotations

from importlib import import_module

from ..workload import Stage, Variant, Workload


def create(case):
    variants = []
    stages = []
    ledgers = {}
    for entry in case["cases"]:
        name, factory, configuration = entry["name"], entry["factory"], entry["case"]
        module, function = factory.split(":")
        try:
            workload = getattr(import_module(module), function)(configuration)
        except Exception as error:
            error.add_note(f"suite member {name}: {factory} {configuration}")
            raise
        if len(workload.variants) != 1:
            raise ValueError("suite members must each contain one prepared implementation")
        variant = workload.variants[0]
        variants.append((name, variant))
        stages.extend(Stage(f"{name}/{stage.name}", stage.invoke, stage.tasks)
                      for stage in variant.stages)
        ledgers[name] = dict(factory=factory, case=configuration, ledger=workload.ledger)

    def restore():
        for name, variant in variants:
            if variant.restore:
                variant.restore()

    def validate():
        for name, variant in variants:
            try:
                variant.validate()
            except Exception as error:
                error.add_note(f"suite validation member {name}")
                raise

    buffers = tuple(buffer for _, variant in variants for buffer in variant.buffers)
    return Workload((Variant("native", tuple(stages), validate, buffers, restore),),
                    ledger=ledgers)
