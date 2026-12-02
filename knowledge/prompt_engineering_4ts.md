# Prompt engineering with the 4T's

The 4T's are a checklist for writing clear prompts: Traits, Task, Tone and Target.

Traits describe who the model should be and how it should behave, for example a careful assistant that never invents facts. Task states exactly what the model must do, including what to do when information is missing. Tone describes how the answer should sound, such as concise and friendly. Target describes the intended reader and their level of knowledge, so the model can pitch the explanation correctly.

Changing one T at a time is a good way to test a prompt, because you can see which part caused a change in the answer. A specific Task that includes a fallback ("say the notes do not cover it") is one of the most effective ways to reduce made-up answers in a RAG application.
