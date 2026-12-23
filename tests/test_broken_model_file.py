"""The reference refuses a damaged model file as the parser does."""
from pathlib import Path

import pytest

from RBDReference.equivalents.reference_backend import ProjectParseError, strict_parse_robot

IIWA14 = Path(__file__).parents[1] / "robot_assets/iiwa14.urdf"


@pytest.mark.parametrize("floating", [False, True])
def test_cut_model_is_refused(tmp_path, floating):
    """Cut at 60 percent, iiwa14 used to load here as a 6-joint arm."""
    text = IIWA14.read_text()
    path = tmp_path / "cut.urdf"
    path.write_text(text[:len(text) * 60 // 100])
    with pytest.raises(ProjectParseError, match="cut.urdf' is not well-formed XML: line 297,"):
        strict_parse_robot(str(path), floating)


def test_parser_output_is_captured(capsys):
    robot, output = strict_parse_robot(str(IIWA14), False)
    assert robot.get_num_vel() == 7
    assert "Total of n = 7 dof" in output and capsys.readouterr().out == ""
