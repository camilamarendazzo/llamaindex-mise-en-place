import asyncio
import random

from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from llama_index.utils.workflow import draw_all_possible_flows


class ProcessingEvent(Event):
    intermediate_result: str


class LoopEvent(Event):
    loop_output: str


class MyWorkflow(Workflow):
    @step
    async def step_one(self, ctx: Context, ev: StartEvent | LoopEvent) -> ProcessingEvent | LoopEvent:
        counter = await ctx.store.get("step_one_counter", 0)
        counter += 1
        await ctx.store.set("step_one_counter", counter)
        if random.randint(0, 1) == 0:
            print("Strike " + str(counter) + ": failed")
            return LoopEvent(loop_output="Back to step one.")
        else:
            print("Strike " + str(counter) + ": good thing happened")
            return ProcessingEvent(intermediate_result="First step complete.")

    @step
    async def step_two(self, ev: ProcessingEvent) -> StopEvent:
        # Use the intermediate result
        final_result = f"Finished processing: {ev.intermediate_result}"
        return StopEvent(result=final_result)


async def main() -> None:
    w = MyWorkflow(timeout=10, verbose=False)
    # draw_all_possible_flows(w, "flow.html")
    result = await w.run()
    print(f"Workflow result: {result}")


if __name__ == "__main__":
    asyncio.run(main())
