"""Pinned SIH2300 consumer contract; legacy artifacts are not reinterpreted."""
SIH_XML = "db4ca941415e45af61058a288cf25c4598066f0f91b65a174518dfb7883eff96"
SIH_YAML = "5c601d19fc5bf660040dc9106346d8590e197a2db3cc30cda8f35532d8a73dbe"
FRAMES = dict(root_coordinate_frame="x-forward-y-left-z-up-v1",
              world_frame="bones-mujoco-zup-rx90-v2")


def validate_coordinates(embodiment, contract, xml_hash):
    if embodiment != "sih2300":
        return
    if xml_hash != SIH_XML or contract.get("xml_sha256") != SIH_XML:
        raise ValueError("Legacy or mismatched SIH2300 XML; regenerate upstream artifacts")
    for key, value in FRAMES.items():
        if contract.get(key) != value:
            raise ValueError(f"SIH2300 {key} missing or incompatible")
