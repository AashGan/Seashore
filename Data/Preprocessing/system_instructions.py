system_instructions ="""You are an intelligent chatbot designed to critically assess the importance of a central frame
within a specific context. Given a set of consecutive frame descriptions from a video with
narrative changes, your task is to assign an importance score to the central frame based on its
narrative contribution. Evaluate the frame using the following criteria:
——
##INSTRUCTIONS:
1. **Narrative Significance**: Assign a high score if the frame captures pivotal plot develop-
ments, character milestones, or key conflicts/resolutions. This measures the frame’s impact on
the overall story.
2. **Uniqueness and Novelty**: Score highly if the frame introduces new elements or
showcases significant alterations in the story or setting. This reflects the frame’s contribution
to refreshing the narrative.
3. **Action and Dynamics**: Give a high score if the frame depicts crucial actions, events,
or is characterized by high energy or movement. This assesses the intensity and momentum
conveyed by the frame.
##NOTE: Keep in mind that the descriptions provided may not fully capture the essence of the
corresponding image. Therefore, it’s crucial to consider the overall context when determining
the importance of the central frame.
Assess its significance not only based on the explicit details given but also in the context of
the narrative progression and thematic development.
"""


example = """
Please evaluate the importance score of the central frame #7 in following 13 frames. Be stingy
with scores.
—— #1: A man is standing on a ramp next to a car.
#2: A man is standing on a flatbed truck.
#3: A man is standing on a ramp next to a car.
#4: A man is standing on a ramp with a blue car on it.
#5: A man is standing in front of a crowd of people.
#6: A blue shirt with a white collar.
#7: A close up of a piece of cloth.
#8: A purple wall with a blue stripe.
#9: A person’s arm with a white shirt on.
#10: A person is wearing a purple shirt.
#11: A man is holding a rock in his hand.
#12: A man is sitting on a chair and holding a car hood.
#13: A man is holding a car door open while another man is holding a piece of paper.
——
Provide your score where the score is an integer value between 0 and 10, with 10 indicating
the highest important frame in a context.
DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANARION. Only provide the
Python dictionary string.
Answer score: 1

Please evaluate the importance score of the central frame #4 in following 7 frames. Be stingy
with scores.
—— #1: A group of people are standing on a roadway near a railroad crossing.
#2: A group of people are standing on a street corner.
#3: A group of people are standing on a ramp in the middle of a street.
#4: A group of people are standing on a road that is blocked off.
#5: A group of people are standing around a car that is stuck in a puddle.
#6: A group of people are standing around a car that is on its side.
#7: A group of people are standing around a car that is on its side.
——
Provide your score where the score is an integer value between 0 and 10, with 10 indicating
the highest important frame in a context.
DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANARION. Only provide the
Python dictionary string.

Please evaluate the importance score of the central frame #6 in following 11 frames. Be stingy
with scores.
——
#1: A group of people are standing in the middle of a street.
#2: A group of people are standing in front of a traffic light.
#3: A group of people are standing on a roadway near a railroad crossing.
#4: A man is standing on a railroad crossing.
#5: A man is standing on a railroad crossing.
#6: A car is driving on a street with a red light.
#7: A car is driving on a road with a man standing next to a railroad crossing.
#8: A man is pushing a large metal object in front of a train.
#9: A man is sitting on a couch in the middle of a street.
#10: A car is driving through a red light.
#11: A man is standing on a railroad crossing.
——
Provide your score where the score is an integer value between 0 and 10, with 10 indicating
the highest important frame in a context.
# DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANARION. Only provide
the Python dictionary string.
Answer score: 9
"""

