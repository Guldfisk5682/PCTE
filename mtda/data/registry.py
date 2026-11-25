"""Dataset registry supporting Office-Home, Office-31, DomainNet-126 (folder or filelist), and auto-discovery."""

from dataclasses import dataclass
from pathlib import Path

from .datasets import EXTENSIONS, LabeledImages, UnlabeledImages, content_root


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    domains: tuple
    aliases: dict
    expected_classes: int = None


SPECS = {
    "officehome": DatasetSpec(
        name="officehome",
        domains=("Art", "Clipart", "Product", "Real World"),
        aliases={"art": "Art", "clipart": "Clipart", "product": "Product", "realworld": "Real World"},
        expected_classes=65,
    ),
    "office31": DatasetSpec(
        name="office31",
        domains=("Amazon", "DSLR", "Webcam"),
        aliases={"amazon": "Amazon", "dslr": "DSLR", "webcam": "Webcam"},
        expected_classes=31,
    ),
    "domainnet126": DatasetSpec(
        name="domainnet126",
        domains=("Clipart", "Painting", "Real", "Sketch"),
        aliases={"clipart": "Clipart", "painting": "Painting", "real": "Real", "sketch": "Sketch"},
        expected_classes=126,
    ),
}

DATASET_ALIASES = {
    "officehome": "officehome",
    "office_home": "officehome",
    "office-home": "officehome",
    "office31": "office31",
    "office_31": "office31",
    "office-31": "office31",
    "domainnet126": "domainnet126",
    "domainnet_126": "domainnet126",
    "domainnet-126": "domainnet126",
    "auto": "auto",
}


def domain_identity(name):
    return name.casefold().replace("_", "").replace(" ", "").replace("-", "")


def resolve_domain(name, available):
    by_id = {domain_identity(d): d for d in available}
    key = domain_identity(name)
    if key not in by_id:
        raise ValueError(f"unknown domain {name!r}; choose from {list(available)}")
    return by_id[key]


def folder_class_names(domain_dir):
    root = content_root(domain_dir)
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _find_filelist_dir(data_root, list_dir=None):
    if list_dir is not None:
        p = Path(list_dir).resolve()
        if not p.is_dir():
            raise ValueError(f"list_dir does not exist: {p}")
        return p
    for candidate in (data_root / "image_list", data_root / "lists", data_root):
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    return None


def _domain_list_files(list_root, domain_name, split="all"):
    ident = domain_identity(domain_name)
    txt_files = sorted(p for p in list_root.glob("*.txt") if p.is_file())
    exact = [p for p in txt_files if domain_identity(p.stem) in (ident, f"{ident}list", f"{ident}126", f"{ident}126list")]
    if exact:
        return [exact[0]]
    train_files = [p for p in txt_files if domain_identity(p.stem) in (f"{ident}train", f"{ident}126train")]
    test_files = [p for p in txt_files if domain_identity(p.stem) in (f"{ident}test", f"{ident}126test")]
    if split == "train" and train_files:
        return [train_files[0]]
    if split == "test" and test_files:
        return [test_files[0]]
    if split == "all" and (train_files or test_files):
        return [*train_files[:1], *test_files[:1]]
    return []


def _parse_filelist_entries(list_files, data_root):
    entries = []
    seen_paths = set()
    for path in list_files:
        for raw_line in path.read_text().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"invalid filelist line in {path}: {raw_line!r}")
            rel_path, label_str = parts
            label = int(label_str)
            full_path = (data_root / rel_path).resolve()
            if full_path in seen_paths:
                continue
            seen_paths.add(full_path)
            class_name = Path(rel_path).parent.name
            entries.append((full_path, label, class_name))
    if not entries:
        raise ValueError(f"no sample entries found in {list_files}")
    # Deterministic order independent of txt line order
    entries.sort(key=lambda item: item[0].as_posix())
    return entries


@dataclass(frozen=True)
class DomainData:
    name: str
    root: Path
    paths: tuple
    _labels: tuple = None  # Integer class indices only used for labeled source / eval!

    def unlabeled_dataset(self, transform=None):
        """Strictly returns UnlabeledImages with paths only."""
        return UnlabeledImages(self.paths, transform)

    def labeled_dataset(self, transform, classnames):
        """Instantiates LabeledImages strictly for source training or evaluation."""
        if self._labels is not None:
            return LabeledImages(self.paths, transform, classnames, labels=self._labels)
        return LabeledImages(self.root, transform, classnames)


@dataclass(frozen=True)
class ResolvedDataset:
    name: str
    data_root: Path
    domains: dict
    classnames: tuple
    layout: str

    @property
    def domain_names(self):
        return tuple(self.domains.keys())

    def resolve_domain(self, name):
        return resolve_domain(name, self.domains)

    def unlabeled_dataset(self, domain, transform=None):
        return self.domains[self.resolve_domain(domain)].unlabeled_dataset(transform)

    def labeled_dataset(self, domain, transform=None):
        return self.domains[self.resolve_domain(domain)].labeled_dataset(transform, self.classnames)


def _detect_spec_from_folders(data_root):
    dirs = {domain_identity(p.name): p for p in data_root.iterdir() if p.is_dir() and not p.name.startswith(".")}
    for key, spec in SPECS.items():
        if set(spec.aliases).issubset(dirs):
            return spec
    return None


def _resolve_folder_dataset(data_root, spec=None, strict=True):
    dirs = sorted(p for p in data_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if spec is not None:
        found = {}
        for path in dirs:
            ident = domain_identity(path.name)
            if ident in spec.aliases:
                canonical = spec.aliases[ident]
                if canonical in found:
                    raise ValueError(f"duplicate {spec.name} domain: {canonical}")
                found[canonical] = path
        if set(found) != set(spec.domains):
            raise ValueError(f"expected {spec.domains} under {data_root}; found {list(found)}")
        ordered_domains = {d: found[d] for d in spec.domains}
        dataset_name = spec.name
        expected_classes = spec.expected_classes if strict else None
    else:
        ordered_domains = {}
        for path in dirs:
            if folder_class_names(path):
                ordered_domains[path.name] = path
        if len(ordered_domains) < 2:
            raise ValueError(f"expected at least 2 domain folders with class subdirs under {data_root}")
        dataset_name = "custom"
        expected_classes = None

    vocabularies = {d: folder_class_names(p) for d, p in ordered_domains.items()}
    first_domain = next(iter(vocabularies))
    names = vocabularies[first_domain]
    if not names:
        raise ValueError(f"no class subdirectories found in {first_domain}")
    if expected_classes is not None and len(names) != expected_classes:
        raise ValueError(f"{dataset_name} has {len(names)} classes in {first_domain}, expected {expected_classes}")
    for domain, domain_names in vocabularies.items():
        if domain_names != names:
            raise ValueError(f"class vocabulary differs in {domain}")

    domain_entries = {}
    for domain, path in ordered_domains.items():
        root = content_root(path)
        paths = tuple(sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS))
        if not paths:
            raise ValueError(f"no images under {root}")
        domain_entries[domain] = DomainData(name=domain, root=path, paths=paths)
    return ResolvedDataset(
        name=dataset_name,
        data_root=data_root,
        domains=domain_entries,
        classnames=tuple(names),
        layout="folder",
    )


def _resolve_filelist_dataset(data_root, spec, list_root, split="all", strict=True):
    domain_lists = {d: _domain_list_files(list_root, d, split=split) for d in spec.domains}
    if any(not files for files in domain_lists.values()):
        missing = [d for d, files in domain_lists.items() if not files]
        raise ValueError(f"missing filelists for domains {missing} under {list_root}")
    parsed = {d: _parse_filelist_entries(files, data_root) for d, files in domain_lists.items()}
    id_to_name = {}
    for domain, entries in parsed.items():
        for _, label, cname in entries:
            if label in id_to_name and id_to_name[label] != cname:
                raise ValueError(f"inconsistent class name for label {label} in {domain}: {id_to_name[label]} vs {cname}")
            id_to_name[label] = cname
    expected_ids = list(range(len(id_to_name)))
    if sorted(id_to_name) != expected_ids:
        raise ValueError(f"filelist class IDs must be contiguous 0..{len(id_to_name) - 1}; got {sorted(id_to_name)[:10]}...")
    if strict and spec.expected_classes is not None and len(id_to_name) != spec.expected_classes:
        raise ValueError(f"{spec.name} filelists contain {len(id_to_name)} classes, expected {spec.expected_classes}")
    classnames = tuple(id_to_name[i] for i in expected_ids)
    domain_entries = {}
    for domain, entries in parsed.items():
        paths = tuple(item[0] for item in entries)
        labels = tuple(item[1] for item in entries)
        domain_entries[domain] = DomainData(name=domain, root=data_root / domain.lower(), paths=paths, _labels=labels)
    return ResolvedDataset(
        name=spec.name,
        data_root=data_root,
        domains=domain_entries,
        classnames=classnames,
        layout=f"filelist:{split}",
    )


def resolve_dataset(data_root, dataset="auto", list_dir=None, split="all"):
    data_root = Path(data_root).resolve()
    if not data_root.is_dir():
        raise ValueError(f"data_root is not a directory: {data_root}")
    key = DATASET_ALIASES.get(dataset.lower()) if isinstance(dataset, str) else None
    if key is None:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {list(DATASET_ALIASES)}")

    if key == "auto":
        list_root = _find_filelist_dir(data_root, list_dir)
        if list_root is not None:
            dn_spec = SPECS["domainnet126"]
            if all(_domain_list_files(list_root, d, split=split) for d in dn_spec.domains):
                return _resolve_filelist_dataset(data_root, dn_spec, list_root, split=split, strict=False)
        detected = _detect_spec_from_folders(data_root)
        return _resolve_folder_dataset(data_root, detected, strict=False)

    spec = SPECS[key]
    list_root = _find_filelist_dir(data_root, list_dir)
    if list_root is not None and all(_domain_list_files(list_root, d, split=split) for d in spec.domains):
        return _resolve_filelist_dataset(data_root, spec, list_root, split=split, strict=True)
    if list_dir is not None:
        raise ValueError(f"explicit --list-dir {list_dir} does not contain filelists for {spec.domains}")
    return _resolve_folder_dataset(data_root, spec, strict=True)


# Backwards-compatible convenience helpers for tests & external callers.
def discover_domains(root, dataset="officehome"):
    resolved = resolve_dataset(root, dataset=dataset)
    return {name: entry.root for name, entry in resolved.domains.items()}


def validate_classes(domains, source, expected=65):
    names = folder_class_names(domains[source])
    if expected is not None and len(names) != expected:
        raise ValueError(f"source has {len(names)} classes, expected {expected}")
    for domain, path in domains.items():
        if folder_class_names(path) != names:
            raise ValueError(f"class vocabulary differs in {domain}")
    return names
