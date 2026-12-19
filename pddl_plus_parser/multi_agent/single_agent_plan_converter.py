"""Module to convert single agent plans to multi-agent plans with joint actions."""
import logging
import re
from pathlib import Path
from typing import List, Tuple, Set

from pddl_plus_parser.models import (
    Domain,
    ActionCall,
    Operator,
    JointActionCall,
    NOP_ACTION,
    Problem,
    State,
    GroundedPredicate,
    NumericalExpressionTree,
    PDDLFunction,
)
from pddl_plus_parser.multi_agent.common import create_initial_state, apply_actions

PLAN_COMPONENT_REGEX = r"[\d+ : ]?\(([\w+\s?-]+)\)"
NEGATED_LITERAL_REGEX = re.compile(r"\(not (\(.*\))\)")


def _bare_literal(representation: str) -> str:
    """Strips a negation, so that a delete effect and a precondition name the same literal.

    The parser renders a negative literal as ``(not (p a b))`` and a positive one as ``(p a b)``.
    """
    match = NEGATED_LITERAL_REGEX.fullmatch(representation)
    return match.group(1) if match else representation


class PlanConverter:
    """Class that converts single agent plans to multi-agent plans with joint actions."""

    ma_domain: Domain
    logger: logging.Logger

    def __init__(self, ma_domain: Domain):
        self.ma_domain = ma_domain
        self.logger = logging.getLogger(__name__)

    def _extract_plan_actions(
        self, plan: str, agent_names: List[str]
    ) -> List[Tuple[ActionCall, str]]:
        """Extracts the actions from the multi-agent plan.

        :param plan: the multi-agent plan.
        :param agent_names: the names of the agents.
        :return: the list tuples containing the action and the agent that executes it.
        """
        self.logger.info(f"Extracting the actions from the multi-agent plan:\n{plan}")
        matches = re.finditer(PLAN_COMPONENT_REGEX, plan, re.MULTILINE)
        plan_seq = []
        for match in matches:
            action_sequence = match.group(1)
            self.logger.debug(f"action sequence - {action_sequence}")
            action_components = action_sequence.lower().split()
            action_name = action_components[0]
            action_parameters = action_components[1:]
            # assuming that only one agent executes an action
            executing_agent = [
                param for param in action_parameters if param in agent_names
            ][0]
            plan_seq.append(
                (ActionCall(action_name, action_parameters), executing_agent)
            )

        return plan_seq

    def _extract_grounded_preconditions(
        self, operator: Operator
    ) -> Tuple[Set[str], Set[str], Set[str]]:
        """Extracts the grounded preconditions of the operator.

        Iterating a grounded precondition flattens its nested conditions and yields
        ``(binary operator, condition)`` pairs.

        :param operator: the operator.
        :return: the positive literals, the negated literals (both as bare literals), and every
            numeric function that appears in a numeric precondition.
        """
        self.logger.debug("Extracting the grounded preconditions of the operator!")
        positive_preconditions = set()
        negative_preconditions = set()
        numeric_preconditions = set()
        for _, precondition in operator.grounded_preconditions:
            if isinstance(precondition, GroundedPredicate):
                literal = _bare_literal(precondition.untyped_representation)
                if precondition.is_positive:
                    positive_preconditions.add(literal)
                else:
                    negative_preconditions.add(literal)

            elif isinstance(precondition, NumericalExpressionTree):
                for node in precondition:
                    if node.is_leaf and isinstance(node.value, PDDLFunction):
                        numeric_preconditions.add(node.value.untyped_representation)

        return positive_preconditions, negative_preconditions, numeric_preconditions

    def _extract_grounded_effects(
        self, operator: Operator
    ) -> Tuple[Set[str], Set[str], Set[str]]:
        """Extracts the grounded add and delete effects of the operator.

        :param operator: the operator.
        :return: the grounded add effects, the delete effects as bare literals, and the
            affected numeric functions.
        """
        self.logger.debug(
            "Extracting the grounded add and delete effects of the operator!"
        )
        add_effects = set()
        delete_effects = set()
        numeric_effects = set()
        for effect in operator.grounded_effects:
            for discrete_effect in effect.grounded_discrete_effects:
                if discrete_effect.is_positive:
                    add_effects.add(discrete_effect.untyped_representation)
                else:
                    delete_effects.add(_bare_literal(discrete_effect.untyped_representation))

            for numeric_effect in effect.grounded_numeric_effects:
                affected_variable = numeric_effect.root.children[
                    0
                ].value.untyped_representation
                numeric_effects.add(affected_variable)

        return add_effects, delete_effects, numeric_effects

    def _validate_well_defined_action_insertion(
        self,
        combined_actions: List[ActionCall],
        next_action: Operator,
        should_validate_interference: bool = True,
    ) -> bool:
        """Validates that adding the new grounded action keeps the joint action well-defined.

        The new action may join the joint action only if it does not interfere with the actions
        already in it, in either direction:
            - no add/delete clash: one action adds a literal that another deletes;
            - no action deletes a positive precondition of another, or adds a negated one;
            - no two actions write the same numeric function;
            - no action writes a numeric function that appears in a numeric precondition of
              another;
            - no two actions read the same numeric function in their numeric preconditions
              (stricter than non-interference).

        :param combined_actions: the currently constructed joint action.
        :param next_action: the new action to consider to add to the joint action.
        :param should_validate_interference: whether to apply every rule above. If False, only
            the shared numeric writer is checked, so interacting actions may share a step.
        :return: whether the joint action stays well-defined with the new action.
        """
        self.logger.debug("Validating that the literals are well-defined!")
        accumulated_add_effects = set()
        accumulated_delete_effects = set()
        accumulated_positive_preconditions = set()
        accumulated_negative_preconditions = set()
        accumulated_affected_numeric_functions = set()
        accumulated_precondition_numeric_functions = set()
        for action_call in combined_actions:
            if action_call.name == NOP_ACTION:
                continue

            op = Operator(
                self.ma_domain.actions[action_call.name],
                self.ma_domain,
                action_call.parameters,
            )
            op.ground()
            action_add_effects, action_del_effects, numeric_effects = self._extract_grounded_effects(op)
            accumulated_add_effects.update(action_add_effects)
            accumulated_delete_effects.update(action_del_effects)
            accumulated_affected_numeric_functions.update(numeric_effects)
            positive_preconditions, negative_preconditions, numeric_preconditions = (
                self._extract_grounded_preconditions(op)
            )
            accumulated_positive_preconditions.update(positive_preconditions)
            accumulated_negative_preconditions.update(negative_preconditions)
            accumulated_precondition_numeric_functions.update(numeric_preconditions)

        next_add_effects, next_del_effects, next_numeric_effects = self._extract_grounded_effects(next_action)
        next_positive_preconditions, next_negative_preconditions, next_numeric_preconditions = (
            self._extract_grounded_preconditions(next_action)
        )

        if not should_validate_interference:
            return not (accumulated_affected_numeric_functions & next_numeric_effects)

        conflicts = (
            # add/delete clash
            (accumulated_add_effects & next_del_effects)
            or (accumulated_delete_effects & next_add_effects)
            # a delete of the other's positive precondition, in either direction
            or (accumulated_positive_preconditions & next_del_effects)
            or (accumulated_delete_effects & next_positive_preconditions)
            # an add of the other's negated precondition, in either direction
            or (accumulated_negative_preconditions & next_add_effects)
            or (accumulated_add_effects & next_negative_preconditions)
            # numeric: a shared writer, or a write of the other's precondition function
            or (accumulated_affected_numeric_functions & next_numeric_effects)
            or (accumulated_precondition_numeric_functions & next_numeric_effects)
            or (accumulated_affected_numeric_functions & next_numeric_preconditions)
            # numeric: a function read by both
            or (accumulated_precondition_numeric_functions & next_numeric_preconditions)
        )
        if conflicts:
            self.logger.debug(f"The new action interferes with the joint action on {sorted(conflicts)}")
        return not conflicts

    def _validate_well_defined_joint_action(
        self,
        current_state: State,
        combined_actions: List[ActionCall],
        next_action: ActionCall,
        next_executing_agent: str,
        agent_names: List[str],
        should_validate_concurrency_constraint: bool = True,
    ) -> bool:
        """Validates if the joint action is well-defined.

        Note: the method in which the algorithm validates if a joint-action is well-defined is as follows:
            1. if the next action's executing agent already appears in the joint action,
                then the joint action is not well-defined.
            2. for each grounded literal in the joint action, if the preconditions contain contradictions,
                or the effects contain contradictions, then the joint action is not well-defined.

        We define a contradiction as the following:
            If a fluent and its negation exist in the same time, then it is considered a contradiction.
            Another example for a contradiction is a violation of the concurrency constraint which means, in our case,
            that more than one agent is interacting with an object.

        :param combined_actions: the joint action that is currently constructed.
        :param next_action: the new action to consider to add to the joint action.
        :param next_executing_agent: the agent that executes the new action.
        :param agent_names: the names of the agents.
        :param should_validate_concurrency_constraint: whether to validate the concurrency constraint.
        :return: whether the joint action with the new action is well-defined.
        """
        self.logger.info(
            f"Validating the joint action with the new action {str(next_action)}"
        )
        next_agent_action_index = agent_names.index(next_executing_agent)
        if combined_actions[next_agent_action_index].name != NOP_ACTION:
            self.logger.debug(
                "The agent already executes an action in the joint action"
            )
            return False

        joint_action = JointActionCall(actions=combined_actions)
        if (
            len(
                set(joint_action.joint_parameters).intersection(
                    set(next_action.parameters)
                )
            )
            > 0
            and should_validate_concurrency_constraint
        ):
            self.logger.debug("The new action violates the concurrency constraint!")
            return False

        next_action_op = Operator(
            self.ma_domain.actions[next_action.name],
            self.ma_domain,
            next_action.parameters,
        )
        next_action_op.ground()
        if not next_action_op.is_applicable(current_state):
            return False

        # Turning the concurrency constraint off lets actions interact freely, as before: the
        # interference rules apply only while it is on.
        return self._validate_well_defined_action_insertion(
            combined_actions,
            next_action_op,
            should_validate_interference=should_validate_concurrency_constraint,
        )

    def _create_joint_actions(
        self,
        problem: Problem,
        plan_actions: List[Tuple[ActionCall, str]],
        agent_names: List[str],
        should_validate_concurrency_constraint: bool = True,
    ) -> List[JointActionCall]:
        """Creates the joint actions from the single agent actions.

        :param plan_actions: the single agent actions.
        :param agent_names: the names of the agents.
        :param should_validate_concurrency_constraint: whether to validate the concurrency constraint.
        :return: the joint actions.
        """
        self.logger.info(
            "Creating the joint actions from the single agent action plan!"
        )
        joint_actions = []
        current_state = create_initial_state(problem)
        while len(plan_actions) > 0:
            self.logger.debug(
                "Initializing joint action to have only NOP for all the agents"
            )
            joint_action = [ActionCall(NOP_ACTION, []) for _ in agent_names]
            action, agent = plan_actions.pop(0)
            joint_action[agent_names.index(agent)] = action

            if len(plan_actions) == 0:
                joint_actions.append(JointActionCall(joint_action))
                break

            next_action, next_executing_agent = plan_actions[0]
            while self._validate_well_defined_joint_action(
                current_state,
                joint_action,
                next_action,
                next_executing_agent,
                agent_names,
                should_validate_concurrency_constraint,
            ):
                joint_action[
                    agent_names.index(next_executing_agent)
                ] = plan_actions.pop(0)[0]

            self.logger.debug(
                f"Created the joint action {[str(action) for action in joint_action]}"
            )
            current_state = apply_actions(
                self.ma_domain,
                current_state,
                [action for action in joint_action if action.name != NOP_ACTION],
            )
            joint_actions.append(JointActionCall(joint_action))

        return joint_actions

    def convert_plan(
        self,
        problem: Problem,
        plan_file_path: Path,
        agent_names: List[str],
        should_validate_concurrency_constraint: bool = True,
    ) -> List[JointActionCall]:
        """Converts a single agent plan to a multi-agent plan containing joint actions.

        :param problem: the problem that the plan solves.
        :param plan_file_path: the path to the original single agent plan.
        :param agent_names: the names of the agents that appear in the plan.
        :param should_validate_concurrency_constraint: whether to validate the concurrency constraint.
        :return: the list of joint actions describing the multi-agent plan.
        """
        with open(plan_file_path, "rt") as plan_file:
            plan_data = self._extract_plan_actions(plan_file.read(), agent_names)
            plan_actions = self._create_joint_actions(
                problem, plan_data, agent_names, should_validate_concurrency_constraint
            )

        return plan_actions

    @staticmethod
    def export_plan(plan_file_path: Path, plan_actions: List[JointActionCall]):
        """Exports the multi-agent plan to a file.

        :param plan_file_path: the path to the file to export the plan to.
        :param plan_actions: the list of joint actions to export.
        """
        with open(plan_file_path, "wt") as plan_file:
            plan_file.writelines(
                [f"{str(joint_action)}\n" for joint_action in plan_actions[:-1]]
            )
            plan_file.write(str(plan_actions[-1]))
