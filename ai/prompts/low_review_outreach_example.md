# Predictive Pulse – AI Outreach Example

## Interaction Details

- **Date:** November 29, 2026
- **AI Model:** GPT-6
- **Purpose:** Draft a customer service message for an order identified as high risk by the Logistic Regression model.
- **Order selection:** One of the highest-risk orders from the model's top 5% test-set predictions.
- **Predicted risk:** 99.73%

## Human-Verified Order Summary

The selected order contained:
- 6 items across 6 unique products
- 5 sellers
- Product total: R$163.19
- Freight total: R$53.99
- Estimated delivery time: 41.46 days

The order's actual outcome was classified as a low review (score 1 or 2). This outcome was used to verify the example for the project, but was not provided to the AI as a reason for contacting the customer.

## Prompt Submitted to AI

You are assisting the Customer Experience team at an online marketplace.

Draft a short, friendly, and professional customer service outreach message for a customer whose order was identified as high risk by a predictive model.

Order information:
- 6 items across 6 unique products
- 5 sellers
- Product total: R$163.19
- Freight total: R$53.99
- Estimated delivery time: approximately 41.46 days
- Model-predicted risk: 99.73%

Write a general check-in message asking whether the customer's experience is going smoothly.

Requirements:
- Use a warm, empathetic, professional tone.
- Do not claim that the order is late or that a problem occurred.
- Do not mention the model, risk score, or predicted review.
- Do not promise refunds, compensation, or other actions.
- Keep the message concise.
- The message is a draft for human review, not something to send automatically.

## AI-Generated Response

Hello,

We hope you're doing well! We wanted to check in regarding your recent order and see how your shopping experience has been so far.

If you have any questions or need assistance with your order, our customer service team would be happy to help.

Thank you for shopping with us!

## Human Review and Verification

The AI-generated message was reviewed for accuracy, tone, and unsupported claims. It does not assume that a delivery issue occurred or promise any compensation.

The message is intended as a draft that a Customer Experience representative would review and approve before any customer contact.

**Human decision:** Acceptable as a general customer check-in draft.