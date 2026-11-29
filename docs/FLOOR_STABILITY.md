# Floor fitting and knee stability

Version 0.4.35 fixes a knee-direction reversal during Floor Contact. A nearly
straight leg could have a projected hinge angle cross zero even while its actual
three-dimensional knee direction changed smoothly. The previous floor pass used
that sign to choose between two bent solutions, producing a sudden knee flip.

Version 0.4.36 separates the ankle aim from the additional knee flexion needed
for contact. It carries the calibrated knee hinge with the posed thigh and
uses its signed bend direction when compressing a nearly straight leg. A
clearly bent knee contributes more of its existing direction. Small lateral
offsets are kept in proportion to the incoming bend. An opposed bend can
retain a small clearance error instead of abruptly crossing to the other side.

Near the reach limits, or when the correction demands a large reorientation,
the geometric fit fades into a bounded joint solve. Bone lengths stay fixed.
The calculation is frame-local and works during live playback and baking.

Floor Contact is not a guarantee that every marker can reach the floor with a
fixed hip. Extreme proportions and inverted poses can retain penetration. Hand
and torso contacts are outside this floor-foot solve. Synthetic rotation and
motion tests check numerical robustness, not arbitrary character quality.
